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

- **Classification by thresholding.** Use the classification head and
  the kogumo-classification skill for 2 to 10 labels. Thresholding the
  regression median gives uncalibrated classes with no probability
  meaning.
- **Boosting past a closed gate.** The residual boosting gate
  exists because boosting usually hurts when out-of-fold residual
  correlation is weak, especially under regime shift. A refusal is
  information.
- **Fine-tuning a single dataset and declaring a win.** Gains are
  small and seed-noisy; best-validation restore often returns near
  the starting checkpoint. Multi-seed, held-out, against the frozen
  checkpoint, or it did not happen. Defaults are `lr=1e-5` and
  pinball selection in both languages; selecting by RMSE alone
  can improve point error while quantile quality worsens.
- **Ensemble of near-identical members.** Caruana selection needs
  diversity: different tiers, context sizes, or model families.
  Five seeds of one tier is one model with extra steps.
- **Mondrian conformal on thin calibration data.** Per-group
  corrections need enough calibration rows per group. When in
  doubt, CQR.

## Stage-3 diet training

- **Row-level validation for a table family.** Splitting rows
  instead of whole tables leaks table identity; validation
  pinball flatters the diet and selection keeps weights that
  do not generalize to new tables. Hold out whole tables,
  ideally a deployment-like group, and keep final test tables
  untouched by training and dose selection.
- **Gentle dose, declared dead.** Rates near 1e-6 to 2e-6
  under-dose a diet by roughly 50x; a null result there says
  nothing about the recommended `lr=1e-4`, 450 steps. The
  opposite error, `lr=1e-3`, breaks the checkpoint. Validate
  dose around 1e-4 on held-out tables.
- **Diet dose on a single table.** `lr=1e-4` is validated for
  many-table diet training, not single-table fine-tuning,
  whose default is `lr=1e-5` with pinball selection. Importing
  the strong dose into one table is how pretrained structure
  gets destroyed quietly.
- **Static specs without donor context.** A spec column is
  constant inside one table and carries no signal there.
  Without mixed donor context (`donor_frac=0.5` default) the
  model cannot learn to use specs; the API refuses
  `donor_frac=0` with `static_cols` declared. Serving donor
  context to a frozen checkpoint is not a substitute: mixing
  without training gave no gain.
- **LoRA or partial tuning as the safe diet.** In package
  experiments both underperformed full fine-tuning at the
  recommended dose. Safer-feeling is not better here; use the
  validation gate for safety instead.
- **Per-table pinball up, decision metric flat.** Aggregate
  totals over a whole held-out group did not improve in the
  bike-share test even as per-table pinball did. Evaluate the
  aggregate your decision uses, on held-out tables, before
  shipping a diet.
- **No kill criteria.** Decide in advance: diet must beat the
  base checkpoint on untouched tables by more than seed
  spread, `best_step` must not be 0, coverage must not worsen,
  and a generic task must not regress if forgetting matters.
  Otherwise keep the base checkpoint and report the refusal.
- **Unfair base comparison.** Diet vs base with different
  context sizes, estimator counts, or context tables measures
  the harness, not the diet. Same context, same estimators,
  same held-out tables.
- **Overwriting the base checkpoint.** Save adapted weights to
  a new path and record base tier, table family, dose, and
  validation history. You need the base for comparison, for
  rollback, and for the next diet.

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
