# Pitfalls

Failure modes seen in practice, roughly in order of how much damage
they do to a conclusion.

## Evaluation

- **Shuffled folds on temporal or grouped data.** Regime neighbors
  leak across the fold boundary; diagnostics, gates, and ensemble
  weights all chase the leak and collapse in deployment. Block by
  time, split by group.
- **In-sample or in-context evaluation.** Predicting rows that were
  in the context measures memorization of context, not
  generalization. Evaluate on rows the model never saw as context.
- **No baseline.** A kogumo RMSE means nothing alone. Median
  predictor and ridge, same split, absolute units, every time.
- **Percentages on small-base metrics.** A 3% RMSE change on a
  small base is usually seed noise. Report absolute deltas and seed
  spread.
- **Coverage without width.** Intervals can always cover by being
  wide. Report empirical coverage and mean width together, on
  held-out data, against the nominal level.
- **Tuning on the test set.** Tier choice, conformal method, gate
  overrides, and fine-tune settings are decisions. Make them on
  validation or out-of-fold predictions.

## Data

- **Categorical features passed raw.** The sklearn interface takes
  numerical columns only. Encode first, with any target encoding
  computed inside training folds only.
- **Leakage features.** Anything unavailable at prediction time, or
  aggregated over rows including the test period, inflates every
  number downstream.
- **Silent context truncation.** Above the tier cap, rows are
  dropped (most recent kept in Python). Check `n_context_` in
  Python, order rows deliberately, disclose truncation.
- **Extrapolation.** Query rows far outside the context range get
  quantile predictions anyway. Flag out-of-range queries instead of
  trusting the interval.
- **Target skew ignored.** A few huge targets dominate RMSE. Decide
  whether the decision cares about the mean, the median, or a tail
  quantile, and evaluate that.

## Modeling choices

- **Classification by thresholding.** Kogumo is regression only.
  Thresholding the median gives uncalibrated classes with no
  probability meaning.
- **Boosting past a closed gate.** The residual boosting gate
  exists because boosting usually hurts when out-of-fold residual
  correlation is weak, especially under regime shift. A refusal is
  information.
- **Fine-tuning a single dataset and declaring a win.** Gains are
  small and seed-noisy; best-validation restore often returns near
  the starting checkpoint. Multi-seed, held-out, against the frozen
  checkpoint, or it did not happen.
- **Ensemble of near-identical members.** Caruana selection needs
  diversity: different tiers, context sizes, or model families.
  Five seeds of one tier is one model with extra steps.
- **Mondrian conformal on thin calibration data.** Per-group
  corrections need enough calibration rows per group. When in
  doubt, CQR.

## Cross-language

- Quantile column arguments: 0-based in Python (`lower=9,
  upper=89`), 1-based in R (`lower = 10, upper = 90`). Defaults
  already encode this; explicit arguments are where it bites.
- Point prediction: Python `predict()` is the median. R
  `predict(type = "numeric")` is the mean over quantiles;
  `type = "median"` is q050. State which one you report.
- Conformal `predict_quantiles` adjusts the interval columns;
  monotonicity against neighboring unadjusted columns is not
  guaranteed. Use `predict_interval` for the calibrated interval.

## Explainability claims

- Permutation importance is not causal, in either scope. Query
  scope and context scope answer different questions.
- Local explanations are occlusion contributions, not Shapley
  values. Do not label them Shapley.
- PDP extrapolates into unseen feature combinations; prefer ALE
  under correlated features.
- Context influence shows which context rows move a prediction.
  It is a diagnostic, not evidence about the world.
