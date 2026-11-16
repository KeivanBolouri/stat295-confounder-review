# Sequential contrast acquisition

This package implements and tests a model-based research candidate for budgeted
confounder recovery. It is a separate development study from the course report.
It does not establish a new optimal algorithm or publication-level novelty.

## Decision and acquisition targets

The final decision chooses among six rules: treat nobody, ages 65+, 60+, 55+,
50+, or everybody. Its value improvement over no treatment is

    W(d) = sum_h p_H(h) d(h) tau(h).

In simulations, regret is max_d W(d) minus the true value of the selected rule.
The observed NHANES masking experiment measures loss to a fitted reference
functional; causal clinical regret is unknown.

Every review completes a record: it purchases both ordered fields for cost 3
when neither is known, or the second field for cost 2 when the first is known.
All algorithms receive the same paid uniform pilot, pattern quotas, review cost,
and number of completed records. Initial recording is free and shared.

## Visible-data model

The cheap variables H, A and Y are observed for all records. Conditional recovery
models estimate

    theta1(h,a,y) = P(L1=1 | h,a,y)
    theta2(h,a,y,l1) = P(L2=1 | h,a,y,l1).

The learner reconstructs the joint law, obtains outcome means conditional on
treatment and confounders, and standardizes over the confounder distribution.
This is the same bounded finite-cell estimator as in the comparison study.
It requires appropriate recording assumptions, treatment support and sufficient
cell counts for a causal interpretation; those conditions are not verified for
natural missingness or statin treatment in NHANES.

The planner receives only visible sufficient statistics and observable review
groups. Unknown latent fields are replaced before any planning call. The review
environment releases a field only after its record has been selected and its
cost accounted for. Missing truth is used separately for simulation evaluation
and for a clearly labeled oracle diagnostic.

## Planning ensemble

For each conditional probability, use independent beta draws with parameters

    successes + lambda * fitted_pooled_prior
    failures  + lambda * (1 - fitted_pooled_prior).

Here lambda=2, and the pooled prior is fitted from the visible records with the
same smoothing as the point learner. Use 128 draws. Each draw induces a joint
law and a vector of all six rule values. The cheap empirical H,A,Y law is held
fixed during planning; the target H masses are supplied as in the baseline.

These are empirical-Bayes planning draws. They condition on an estimated prior,
do not integrate all sources of sampling uncertainty, and are not a calibrated
confidence sequence. No policy is permanently eliminated. Instead, the frequency
with which each policy wins in this ensemble supplies a soft relevance weight.

## Review information

For a potential review a, let z index its possible field outcomes and L_z(theta)
be the reveal likelihood for an ensemble member theta. If both fields are being
recovered, this likelihood is P(L1,L2 | H,A,Y). If L1 is already observed, only
P(L2 | H,A,Y,L1) enters: the known first field is not counted twice.

For policy difference D_jk = W(d_j)-W(d_k), let p_z=E[L_z]. Define

    R_jk(a) = sum_{z:p_z>0} Cov(D_jk,L_z)^2 / p_z.

All expectations in this expression are over the finite planning ensemble.

### Exact finite-ensemble identity

Bayes reweighting gives E[D_jk | z]-E[D_jk]=Cov(D_jk,L_z)/p_z.
Consequently,

    R_jk(a) = Var(D_jk) - sum_z p_z Var(D_jk | z).

This is the law of total variance. It proves nonnegativity and bounds R_jk by the
current ensemble variance. The numerical test compares the covariance expression
against direct reweighting and conditional variances.

This identity does not establish a reduction in frequentist estimator variance
or actual policy regret. The planning ensemble can be misspecified or overly
confident, and the final point estimator is nonlinear.

## How pairs are weighted

For a Gaussian approximation D~N(m,s^2), the posterior opportunity loss for the
option with higher mean is

    B(m,s) = s phi(|m|/s) - |m| Phi(-|m|/s).

At fixed m, its derivative with respect to s^2 is phi(m/s)/(2s). This motivates
a local decision-boundary weight. The implemented pair weight is proportional to

    (ensemble_probability_j_wins + ensemble_probability_k_wins)
       * phi(mean(D_jk)/SD(D_jk)) / (2 SD(D_jk)).

The candidate review priority is the weighted sum of R_jk(a), normalized by cost
when ranking reviews. All pairs share the same ensemble, so the variance of a
policy difference incorporates the covariance between its two values.

The Gaussian approximation, soft winner relevance and extension from two options
to many are design choices, not an exact expected-regret objective.

## Sequential execution

1. Acquire the shared paid uniform pilot, using one-third of the paid budget.
2. Fit using all currently observed cheap, partial and complete information.
3. Form the ensemble and priorities.
4. Complete at most 64 records. At least ceil(10% of each pattern's batch) are
   sampled uniformly; the remainder follow the frozen current priorities.
5. Add only the paid reveals to the sufficient statistics and recompute.
6. Continue to the fixed quotas. If priorities vanish or are nonfinite, use the
   full-score sequential IF rule for that batch.
7. Select the final policy with the same strength-2 plug-in estimator used by all
   methods. Evaluate strengths 0.5 and 8 on those identical acquisitions.

The random component gives every eligible record a chance to be queried when
its pattern has a positive batch quota. It is not a guarantee of improvement
over uniform or Neyman allocation. We do not claim valid inverse-probability
analysis from an unrecorded unconditional adaptive inclusion probability.

## Fair controls

The original six comparison scores are retained. Additional controls separate
use of all available planning records, sequential updating, the full conditional
treatment-effect score, and the gap heuristic. Every sequential control has the
same batch size, exploration, planning records and final estimator.

The full IF score uses mu1(H,L)-mu0(H,L) plus the inverse-treatment-weighted
residual. The original score uses the marginal effect tau(H) as its regression
term. Both versions are included because their conditional missing-information
variances can differ. Sequential Neyman allocation carries cumulative review
counts forward instead of restarting a one-per-cell allocation each batch.

The oracle-gap diagnostic supplies true gaps only to the original gap weight.
Its remaining nuisance estimates and final estimator remain fitted. It measures
one source of planning error and is not a globally optimal oracle.

## What would still be required for a methodological paper

The implementation has meaningful data-visibility and budget guarantees plus an
exact finite-ensemble information identity. A paper claiming a stronger method
would additionally need to establish novelty relative to acquisition, sequential
design and decision-theoretic literature; justify statistical uncertainty under
adaptive recovery; and demonstrate a useful performance advantage on independent
benchmarks. A superiority claim must be supported by the fixed validation,
including the strong sequential controls and all unfavorable results.

The current action set excludes first-only recovery and fixes cost-pattern
quotas. Correlated review outcomes within a frozen batch, empirical-prior bias,
limited ensemble size, unmeasured confounding, recovery error and high-dimensional
covariates are further limitations.

## Primary references

- Wang, S., Yi, S. E., Joshi, S., and Ghassemi, M. (2020). Confounding Feature
  Acquisition for Causal Effect Estimation. PMLR 136:379-396.
  https://proceedings.mlr.press/v136/wang20a.html
- Chen, T. and Lumley, T. (2020). Optimal multiwave sampling for regression
  modeling in two-phase designs. Statistics in Medicine 39:4912-4921.
  https://doi.org/10.1002/sim.8760
- Fiez, T., Jain, L., Jamieson, K. G., and Ratliff, L. (2019). Sequential
  Experimental Design for Transductive Linear Bandits. NeurIPS 32.
  https://proceedings.neurips.cc/paper_files/paper/2019/hash/8ba6c657b03fc7c8dd4dff8e45defcd2-Abstract.html

These references establish relevant prior principles. This code is not a full
reproduction of their original experimental pipelines or a claim that their
theorems apply to this candidate.
