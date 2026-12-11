# Statistical specification

## Target and policy class

For fully observed baseline `X`, binary treatment `A`, outcome `Y`, and
partially observed pretreatment confounders `(L1,L2)`, a policy is `d(X)`.
Higher `Y` is better. Its value is

$$V(d)=E[Y(d(X))].$$

Let `D` contain the training-data 1/21,...,20/21 quantile cutoffs on `X1`,
plus treat-all and treat-none. A cutoff treats if `X1 > cutoff`. Duplicate
cutoffs are removed. Regret is relative to the best member of this same
replicate-specific class, not the best unconstrained policy.

## Assumptions

Consistency and conditional exchangeability hold given `V=(X,L1,L2)`;
treatment probabilities are positive. Put `Z0=(X,A,Y)` and
`Z1=(X,A,Y,L1)`. Recording is monotone with `R2 <= R1` and

$$R_1\perp(L_1,L_2)\mid Z_0, \qquad C_2\perp L_2\mid Z_1,R_1=1,$$

where `R2=R1*C2`. Recording probabilities `pi1(Z0)` and `pi2(Z1)` are
positive. Outcome-dependent recording is permitted because `Y` is observed
in the historical records. A deployed policy uses `X` only and cannot use `Y`.
The synthetic law satisfies these assumptions by construction. Their validity
is not established for the observed NHANES illustration.

## Fixed-policy scores

For `a=0,1`, define the full-data causal AIPW score

$$G_a=\mu_a(V)+\frac{1(A=a)}{p_a(V)}\{Y-\mu_a(V)\},$$

with `p1=e(V)` and `p0=1-e(V)`. Let

$$Q_{1a}=E(G_a\mid Z_1),\qquad Q_{0a}=E(G_a\mid Z_0).$$

These `Q0` and `Q1` are missing-data projection regressions. They should not be
confused with the multi-step reinforcement-learning action-value function.

The sequential augmentation is

$$H_a=Q_{0a}+\frac{R_1}{\pi_1}(Q_{1a}-Q_{0a})
       +\frac{R_2}{\pi_1\pi_2}(G_a-Q_{1a}).$$

For a fixed policy using fully observed `X`,

$$H_d=(1-d(X))H_0+d(X)H_1, \qquad E(H_d)=V(d).$$

This follows by the same iterated-expectation transformation used for the
ATE in Bolouri (2026); the policy weights are measurable with respect to
`Z0`. The fixed-policy extension is used here. This project does not claim
a new general policy-learning regret theorem or finite-sample valid inference.

## What the complete-case comparison actually is

The primary comparator is response-weighted complete-case causal AIPW:

$$H^{CC}_a=\frac{R_2}{\pi_1\pi_2}G_a.$$

Only complete records contribute final score terms. However, both learners
use all information required to estimate the staged recording probabilities,
including `L1` among `R1=1` records. They share the fitted treatment and outcome
regressions. This isolates the role of final sequential augmentation and use
of intermediate patterns.

This comparator is NOT the pure coarsened CCMAR augmented estimator
`Q0 + R2/rho(Z0)*(G-Q0)`. Therefore the paper's exact efficiency-bound identity
must not be presented as a theorem about the implemented estimated-nuisance
comparison. In particular, product recording weights must not silently be
replaced by `P(R2=1|Z0)` when stage-two recording depends on `L1`.

## Nuisance fitting and cross-fitting

Three-fold cross-fitting produces held-out scores. On each training fold:

1. Fit recording logits on `Z0` and `Z1` using the appropriate observed subsets.
2. Fit a treatment logit and an outcome regression on complete records with
   inverse estimated recording weights. Outcome regression is ridge for
   continuous outcomes and a logistic model for binary survival. The outcome
   feature map includes treatment interactions with `X`.
3. Fit the two `Q1` projections with small histogram gradient-boosting models
   among complete records.
4. Fit `Q0` to the stage-two augmented targets among `R1=1` records.
5. Predict scores only on the held-out fold. A term requiring `L1` or `L2` is
   computed only on records where that variable is observed.

The principal settings are fixed before Monte Carlo comparisons: 3 folds,
65 projection boosting iterations, 7 maximum leaves, minimum leaf size 15,
learning rate 0.07, and L2 penalty 2. Treatment probabilities are clipped to
`[0.025,0.975]`; recording probabilities have a lower clip of 0.05. No upper
recording clip below 1 is imposed. Sensitivity to truncation is reported for
the observed application. AIPW score values are not artificially clipped to
the outcome range.

## Independent selection

Each replicate has `n=2000` total records. Half learn two policies from the
same candidate class. The remaining half use one common sequential evaluator.
The paired score difference gives `Delta_hat` and standard error. Choose the
partial-record policy only when

$$\widehat\Delta-1.644854\,\widehat{SE}(\widehat\Delta)>0.$$

This is an asymmetric evidence threshold, not a guarantee of identifying the
better policy. Exact policy ties yield zero difference and zero standard error.
Coverage conditional on non-ties is reported so ties do not conceal poor
coverage. Inference concerns the two trained policies, before the final
selection; ordinary confidence intervals for the final selected maximum are
not claimed.

## Synthetic law

`X1 ~ Uniform(-1,1)` and `X2 ~ Bernoulli(0.5)` independently.
`L1 ~ Bernoulli(expit(-0.2+0.5X1+0.25X2))` and
`L2 ~ Bernoulli(expit(-0.4+0.3X1+0.7L1))`.

Treatment log odds are `-0.25+0.35X1+0.25X2+0.65L1+0.65L2`, multiplied by
3.5 for the overlap stress test. Outcome means are

$$\mu_0=.4+.3X_1+.15X_2+bL_1+.6L_2,\quad
\mu_1=\mu_0+.65X_1-.05,$$

with independent Gaussian noise SD 0.7. The information setting `b` is 0.15
or 1.2; it changes direct prognostic information, not an asserted exact zero
conditional-information limit.

Writing `Yscale=(Y-1)/1.5`, recording logits are
`b1+0.15X1+0.15A+0.2Yscale` and `b2-0.10X1+0.15A+0.2Yscale`.
High recording uses `(b1,b2)=(1.5,1.2)` and low recording uses `(0.8,-0.5)`.
The main 2x2 grid holds stage-two dependence on `L1` at zero, isolating a
common-validity setting. A fifth scenario stresses treatment overlap.

The expected treatment gain of cutoff `c` clipped to `[-1,1]` is exactly
`0.1625*(1-c*c)-0.025*(1-c)`. The smooth baseline mean is computed by
100-point Gaussian quadrature. Consequently differences and regrets have
no independent test-simulation noise. Hidden full-data values are accessible
only to the oracle tests and fully observed reference learner.

## NHANES-covariate benchmark

Use the weighted empirical covariate distribution of complete NHANES cohort
records. Draw covariates with replacement, independently generate `A`, `Y`,
and ordered MAR masks, and evaluate true values over the entire weighted
covariate pool. `X1=(age-60)/15`, `X2=male`, `L1=(BMI-28)/7`, and
`L2=(PIR-2.5)/1.5`, with L's clipped to `[-3,3]` before generation.
Treatment log odds are `-0.2+0.3X1+0.2X2+0.5L1+0.5L2` with the same stress
multiplier. Means are `mu0=.4+.3X1+.15X2+bL1+.5L2` and
`mu1=mu0+.5X1-.05`; noise and recording models follow the synthetic design.
The outcome is a simulated utility, not observed survival or an estimated
clinical statin effect. The complete covariate pool is fixed, so its sampling
uncertainty is not included in Monte Carlo standard errors.

## Observed NHANES application

See README.md and the feasibility audit in the report. PSU-disjoint training
and evaluation prevent cluster leakage; cross-fitting is also PSU-grouped.
Scores use survey weights, but the approximate cluster standard errors are
not a full stratified design-based analysis. True value, regret, and interval
coverage remain unknown and are left blank in real-data tables.
