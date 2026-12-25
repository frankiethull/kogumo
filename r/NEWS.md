# kogumo 0.4.0

* Add explainability tools built for context models, in both
  languages. R gains `kogumo_importance()` (permutation importance
  with query, context, and both scopes: permuting query columns and
  permuting the stored context answer different questions),
  `kogumo_pdp()` and `kogumo_ale()` (median, mean, and interval
  width over a feature grid), `kogumo_context_influence()`
  (leave-block-out context shifts) and `kogumo_nearest_context()`,
  `kogumo_explain()` (local occlusion contributions, not Shapley
  values), and `kogumo_calibration()` (coverage overall and by
  predicted-median group, PIT summary, pinball by level). Tidy
  frames out, plain-sentence print methods.
* Add DALEX and iml adapters `kogumo_dalex()` and `kogumo_iml()`,
  Suggests only, with informative errors when the packages are not
  installed. Python gains the matching `permutation_importance()`,
  `partial_dependence()`, `ale()`, `context_influence()`,
  `nearest_context()`, `explain_prediction()`,
  `calibration_report()`, and `shap_predict_fn()` (a plain callable
  for shap explainers, no shap dependency), plus scikit-learn
  inspection compatibility through the estimator tags.
* Worked examples: `vignette("explainability", package = "kogumo")`
  and `python/examples/explainability.py`.

# kogumo 0.3.0

* Add readable extension interfaces in both languages. R gains
  pipe-friendly S3 wrappers over the functional cores:
  `kogumo_oof()` (honest out-of-fold predictions as a tidy frame,
  blocked folds for temporal data), `kogumo_conformal()` with
  interval prediction and a plain-sentence print method,
  `kogumo_ensemble()` (Caruana weights as a frame, weighted
  prediction), `kogumo_boost()` (gated residual boosting that
  explains refusals), and `kogumo_weights()`. No tidymodels or
  tibble hard dependency; tibble output when tibble is installed,
  data frame otherwise.
* Python gains the matching scikit-learn wrappers:
  `ConformalRegressor`, `CaruanaEnsemble`, and
  `ResidualBoostingRegressor`, all clone and pipeline safe with
  `use()` aliases. The functional cores
  (`conformal_cqr()`, `caruana()`, `boost_gate()`, and the
  `kogumo_` prefixed R equivalents) remain as the low-level layer.
* Examples and the extensions vignette now lead with the readable
  interfaces, functional cores shown after.

# kogumo 0.2.0

* Add `kogumo_finetune()`: adapt a published checkpoint to one
  labeled dataset in native R torch. Resampled context/query
  batches, pinball loss by default (`loss_type = "mse"` for a
  point-mean loss), best-validation weights restored, per-epoch
  validation RMSE in `$finetune_history`. Freeze modes
  `freeze = "none"`, `"head"`, `"icl"`, and `"lora"` (rank-4 LoRA
  on ICL MLP linears, merged back on return). Defaults mirror the
  Python package: `epochs = 75`, `iters_per_epoch = 10`,
  `lr = 1e-6`.
* Add teacher distillation to `kogumo_finetune()`: pass a larger
  tier fit as `teacher` to match its quantiles on the same
  batches, with `distill_alpha` weighting the distillation term.
  `x_unlabeled` adds semi-supervised rows the teacher labels from
  the labeled context, for label-scarce regimes.
* Add `kogumo_save_weights(object, path)`: write adapted weights
  as safetensors, reloadable through the existing `weights_path`
  argument of `kogumo_use()` / `kogumo_fit()`.
* Python/R feature parity: the Python package gains the extension
  functions R already had (`conformal_cqr()`,
  `conformal_mondrian()`, `caruana()`, `boost_gate()`,
  `boost_shrinkage()`, native numpy) and a `save_checkpoint()`
  helper; R gains the fine-tuning and distillation Python already
  had. Both packages now expose the same surface: use/fit,
  quantile prediction, fine-tuning, distillation, conformal
  calibration, Caruana selection, and gated boosting.
* Add vignettes: `extensions` (honest out-of-fold generation,
  boosting gate, Caruana weights, CQR and Mondrian coverage) and
  `finetune-distill` (freeze modes, teacher choice, saving and
  reloading adapted weights).

# kogumo 0.1.2

* Add `kogumo_use()` as an exact alias of `kogumo_fit()`. No
  parameters are trained; fitting stores context for in-context
  learning, so `use` is the more honest verb for a pretrained
  model. Matches `KogumoRegressor.use()` in the Python package.
  `kogumo_fit()` remains for convention, and both return the same
  `kogumo_fit` object.

# kogumo 0.1.1

* Fix reversed quantiles when the inference recipe flips the target
  sign for an estimator. Quantiles are now re-sorted after the
  inverse target transform, so combined quantile output is ascending
  and prediction intervals and coverage are correct. Median and mean
  predictions were unaffected. Adds a regression test with flipped
  and mixed estimator target signs.

# kogumo 0.1.0

* Full pure-R torch translation of the kogumo backbone: grouped
  Fourier cell embedding, interleaved induced column attention and
  row attention, ICL transformer, 99-quantile head. All six tiers,
  including the pico row projection.
* Inference recipe in native R: drop constant columns, standardize,
  per-estimator choice of identity, Yeo-Johnson power, robust scale,
  or rank Gaussian, sigma clipping, sign flips, latin column
  shuffles, 100-column selection, target standardize and flip,
  sorted trimmed estimator averaging.
* `kogumo_fit()` formula and data frame interfaces, `predict()`
  types numeric, median, and quantile.
* Safetensors weights loaded by exact checkpoint parameter name.
  Conversion script in tools/convert_checkpoint.py.
* Parity against Python on a fixed fixture: max absolute quantile
  difference under 1e-5 for every tier.
* Native extensions: Caruana ensemble selection, gated residual
  boosting, CQR and Mondrian conformal calibration.
