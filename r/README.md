# kogumo (R)

A suite of little Kumo tabular foundation models, in pure R.

Seven regression tiers, micro (3.67M) to zepto (0.18M), including
the nano-v1.5 retrain (regression only), predicting 99
quantiles in one in-context pass, plus classification helpers for 2 to
10 labels, nano and atto classification weights published and
downloading by default. Full translation to the
[torch](https://torch.mlverse.org/) package for R, in the style of
brulee's TabICL and TabPFN ports. **No Python. No reticulate.** Not at
runtime, not as a fallback.

## Status

Complete and parity-tested against the Python implementation:

- Backbone: grouped Fourier cell embedding, interleaved induced
  column attention and row attention with readout tokens, ICL
  transformer with length-aware query scaling, 99-quantile head.
  All seven tiers, including the pico row projection.
- Inference recipe in native R: drop constant columns, standardize,
  per-estimator choice of identity, Yeo-Johnson power, robust scale,
  or rank Gaussian, sigma clipping, sign flips, latin column
  shuffles, 100-column selection, target standardize and flip,
  sorted trimmed estimator averaging.
- Formula and data frame interfaces, predict types numeric, median,
  and quantile.
- Fine-tuning in native R torch (`kogumo_finetune()`), including
  freeze modes, LoRA, and teacher distillation, plus stage-3 diet
  training on a family of related tables (`kogumo_diet()`), with
  adapted weights saved as safetensors (`kogumo_save_weights()`).
- Native extensions, two layers: readable pipe-friendly S3
  interfaces (`kogumo_oof()`, `kogumo_conformal()`,
  `kogumo_ensemble()`, `kogumo_boost()`, `kogumo_weights()`) over
  functional cores for Caruana ensemble selection, gated residual
  boosting, and CQR and Mondrian conformal calibration. No hard
  tidymodels or tibble dependency; frames are tibbles when tibble
  is installed, data frames otherwise.
- Classification helpers mirroring Python: calibrated probabilities,
  APS/RAPS conformal sets, gated log-odds boosting, Caruana selection,
  threshold and cost decisions, imbalance tools, explainability, and
  cross-entropy fine-tuning or diet training. Nano and atto
  classification weights are published and download by default.

Parity on a fixed fixture (64 context rows, 16 query rows, 7
columns, with missing values), max absolute quantile difference
against Python: zepto 7.3e-6, atto 2.4e-6, pico 4.5e-6, femto
8.8e-6, nano 9.2e-6, micro 4.5e-6. Cell embedding matches to 5e-9,
row embedding to 3.9e-6. The fixture and generator ship in
inst/testdata and tools/make_parity_fixture.py; the test runs when
KOGUMO_WEIGHTS_DIR points at converted safetensors checkpoints.

Regression weights: safetensors files are published on Hugging Face
for all seven tiers (model.safetensors in each Nanite-Labs repo,
converted from the Python model.pt checkpoints) and are downloaded and
cached on first use. Pass weights_path only to use a local file
instead. Nano and atto classification weights are published the
same way and download by default, cached separately from
regression weights; pass a local classification safetensors file
through `weights_path=` or an explicit backend to override.

## Install

From GitHub (the R package lives in the `r/` subfolder of the
metarepo):

```r
# install.packages("remotes")
remotes::install_github("frankiethull/kogumo", subdir = "r")
```

Or from a local clone:

```r
remotes::install_local("kogumo/r")
```

Requires the torch and safetensors R packages. First use of torch
downloads libtorch via `torch::install_torch()`.

For agents: this package bundles usage skills for agent harnesses
(Hermes, Codex, Claude, Muse, OpenCode, or any harness that reads
the general standard): `kogumo-regression`, `kogumo-classification`,
and `kogumo-experiments`, the full experiment loop (locked split,
baseline, tier sweep, feature ideas, self vs hgb gated boosting,
ensembles, conformal, leaderboard, best-experiment report). Run
`kogumo_install_skills()` once in your project to copy them into
`./.agents/skills/`; `kogumo_skills_path()` locates the bundled
copies. Weights download once from Hugging Face and cache locally;
your table never leaves the machine.

## Example

```r
library(kogumo)

# No parameters are trained; use() hands the pretrained model
# context rows. kogumo_fit() is the same operation.
model <- kogumo_use(y ~ ., data = train, tier = "zepto",
                    num_estimators = 8)
predict(model, new_data = test, type = "numeric")
predict(model, new_data = test, type = "median")
q <- predict(model, new_data = test, type = "quantile")  # q001..q099

# Readable extensions. Honest out-of-fold predictions first
# (blocked = TRUE for temporal data, shuffled folds leak regime
# neighbors there):
oof <- kogumo_oof(y ~ ., data = train, tier = "zepto", folds = 5,
                  seed = 1)
# .row, y, .pred, .pred_median, .pred_lower, .pred_upper, fold

# Calibrated intervals. Calibration rows must not be context rows;
# with no calibration set, kogumo_conformal(model) holds out part
# of the stored context and refits on the rest.
cal <- model |>
  kogumo_conformal(calibration = calibration, alpha = 0.2,
                   method = "mondrian")
predict(cal, new_data = test, type = "interval")
# .pred (median), .pred_lower, .pred_upper

# Caruana ensemble selection over candidate fits, on OOF medians:
ens <- kogumo_ensemble(
  list(zepto = model,
       femto = kogumo_use(y ~ ., data = train, tier = "femto")),
  folds = 5, seed = 1)
kogumo_weights(ens)   # candidate, weight, count
predict(ens, new_data = test, type = "quantile")

# Gated residual boosting. residual = "hgb" swaps the self-boost
# corrector for the vendored histogram gradient boosting tree
# corrector (own C++ core, no XGBoost or LightGBM dependency),
# which captured about six times the pinball gain of self-boosting
# on the census income many-table testbed. Opt-in: kogumo plus
# trees. The gate refuses when OOF residuals
# anti-correlate (temporal regime data); then predict() is the
# base model alone and the refusal is the result.
boosted <- model |> kogumo_boost(folds = 5, seed = 1)
boosted
predict(boosted, new_data = test, type = "median")

# The functional cores underneath, for OOF predictions and
# quantile matrices you already have:
sel <- kogumo_caruana(oof_matrix, y)
gate <- kogumo_boost_gate(base_oof, resid_oof, y)
cal_core <- kogumo_conformal_cqr(q_cal, y_cal, q_test, alpha = 0.2)
```

## Fine-tuning and distillation

`kogumo_finetune()` adapts a published checkpoint to one labeled
dataset: resampled context/query batches, pinball loss through the
model's own recipe, best-validation weights restored. Defaults
mirror the Python package (`epochs = 75`, `iters_per_epoch = 10`,
`lr = 1e-5`, checkpoint selection by validation pinball,
`val_metric = "pinball"`; `val_metric = "rmse"` is still
available and both metrics are recorded). The `lr` default was
raised from 1e-6, which package experiments showed is far too
gentle to move the checkpoint; the validated strong dose
(`lr = 1e-4`, 450 steps) is for many-table diet training below,
not single-table fine-tuning. It returns an updated `kogumo_fit`
object, so `predict()` works as before, with per-epoch
validation pinball and RMSE in `$finetune_history`.

```r
model <- kogumo_use(y ~ ., data = train, tier = "zepto",
                    num_estimators = 8)

# Freeze modes: "none" trains everything, "head" only the output
# head (cheapest, safest on tiny data), "icl" the in-context
# transformer stack plus head, "lora" rank-4 LoRA deltas on ICL
# MLP linears, merged back on return (use a higher lr, ~1e-3).
# Default lr = 1e-5 for full fine-tuning; compare against the
# frozen checkpoint on held-out data before trusting a gain.
tuned <- kogumo_finetune(model, freeze = "head")
tuned$finetune_history
predict(tuned, new_data = test, type = "quantile")

# Distillation: a larger tier as teacher. The student matches the
# teacher's quantiles on the same batches; x_unlabeled adds rows
# the teacher labels from the labeled context (label-scarce case).
teacher <- kogumo_use(y ~ ., data = train, tier = "nano",
                      num_estimators = 8)
student <- kogumo_finetune(model, teacher = teacher,
                           distill_alpha = 1,
                           x_unlabeled = unlabeled_x)

# Persist adapted weights as safetensors and reload them through
# the usual weights_path argument.
kogumo_save_weights(student, "kogumo-zepto-finetuned.safetensors")
reloaded <- kogumo_use(y ~ ., data = train, tier = "zepto",
                       weights_path = "kogumo-zepto-finetuned.safetensors")
```

Worked examples ship as vignettes:
`vignette("finetune-distill", package = "kogumo")` for freeze modes,
teacher choice, and reading the validation history,
`vignette("diet", package = "kogumo")` for stage-3 diet training
on a family of tables, and
`vignette("extensions", package = "kogumo")` for the readable
interfaces, honest out-of-fold generation, the boosting gate,
Caruana weights, and CQR/Mondrian coverage.

## Stage-3 diet training on a family of tables

`kogumo_diet()` continues training a checkpoint on many related
tables that share a schema (stations in a bike-share system,
survey areas in a census release, stores in a retail chain), so
it specializes to that family while staying an in-context model
for new tables from the same family. This is the many-table
counterpart of single-table fine-tuning above. Use it with tens
of tables at minimum, hundreds if you have them, when you will
predict on new tables from the same family. With one table,
fine-tune; with a handful, stay zero-shot and spend context
first.

```r
library(kogumo)

# tables: list of data frames sharing a schema, each containing
# the target column, or list(x = , y = ) elements.
# validation_tables: whole tables held out of training. Without
# them, 20% of tables are split off by table
# (val_table_frac = 0.2).
base <- kogumo_use(target ~ ., data = tables[[1]], tier = "zepto",
                   num_estimators = 8)
adapted <- kogumo_diet(base, tables = tables, target = "target",
                       validation_tables = validation_tables,
                       static_cols = c("capacity", "latitude",
                                       "longitude"))
adapted$diet_history$initial_val_pinball
adapted$diet_history$best_val_pinball
adapted$diet_history$best_step
kogumo_save_weights(adapted, "kogumo-zepto-diet.safetensors")

# New table: reload the adapted weights with its own context.
new_fit <- kogumo_use(target ~ ., data = new_table, tier = "zepto",
                      num_estimators = 8,
                      weights_path = "kogumo-zepto-diet.safetensors")
predict(new_fit, new_data = query, type = "quantile")
```

Recommended setup, which is the default in both languages:
full fine-tuning at `lr = 1e-4`, `steps = 450`,
`context_size = 1024`, `query_size = 256`, `donor_frac = 0.5`,
`val_table_frac = 0.2`, `eval_every = 50`, `seed = 0`,
`n_seeds = 1`, `temporal = FALSE`. Checkpoint selection uses
normalized pinball on whole held-out tables, evaluated at step
0, every `eval_every` steps, and at the end, so the returned
weights are never worse on validation than the starting
checkpoint. Row-level validation splits leak table identity and
flatter the result; hold out whole tables, ideally a
deployment-like group (a whole city, a whole region), and keep
a final set of tables that neither training nor dose selection
touches.

Mixed donor context is what makes static per-table specs
usable. A spec column (capacity, coordinates, a region code) is
constant inside one table, and a constant column carries no
signal. Each training episode therefore builds its context half
from the target table and half from donor blocks of other
tables (`donor_frac = 0.5`), so specs vary inside the context
while the query rows stay on the target table. Declare spec
columns with `static_cols`; the call refuses `donor_frac = 0`
with static columns declared, because that combination cannot
learn from them. Set `temporal = TRUE` for time-ordered tables:
episodes take a contiguous context block followed by the query
block. Set `n_seeds = 3` if the compute budget allows: several
seeds are trained from the same starting checkpoint and
weight-averaged into one checkpoint (model soup), with
`soup_val_pinball` in `$diet_history`.

Evidence, stated plainly. Two public test families, whole groups
held out so no table in validation or test was trained on:

- Bike-share stations, held-out city: held-out-table pinball
  improved from 0.3246 to 0.3162 (zepto) and from 0.3241 to 0.3175
  (atto). The aggregate total over the whole held-out city did not
  improve, and static spec columns tied a no-specs ablation.
- Census survey areas, held-out states: zepto pinball went from
  0.1764 (base checkpoint) to 0.1737 at the recommended dose
  (mean of 3 seeds, sd 0.0001), and the 3-seed soup reached
  0.1735. A gentle dose (`lr = 2e-6`) reached only 0.1759, roughly
  50x under-dosed; `lr = 1e-3` broke the checkpoint. LoRA and
  partial fine-tuning underperformed full fine-tuning, mixing
  donor context into a frozen checkpoint gave no gain, and static
  spec columns helped here.

So gains are real but modest, dose matters more than cleverness,
and the result depends on the family. A diet is a specialization
step with a validation gate, not a guarantee.

Limits and kill criteria. Keep the base checkpoint and abandon
the diet for your family if any of these hold: held-out-table
pinball does not beat the base checkpoint by more than seed
spread; the best step is step 0 (selection returned the starting
weights); an aggregate metric your decision actually uses (for
example a total over a whole held-out group) does not improve
even when per-table pinball does; interval coverage on held-out
tables gets worse; or a generic task you care about regresses
after the diet, which is forgetting. Judge all of that on tables
that were neither trained on nor used to pick the dose, and
report absolute pinball deltas, not percentages on a small base.

Dose is family-dependent, so validate `lr` around 1e-4 on
held-out tables before trusting a diet on a new family, and do
not import the diet dose into single-table fine-tuning, where
the default stays `lr = 1e-5` with pinball selection
(`val_metric = "pinball"`). Worked version:
`vignette("diet", package = "kogumo")`. The Python package
mirrors this as `diet_train()` and `KogumoRegressor.diet()`
with identical defaults, plus a runnable synthetic smoke
example at `python/examples/diet.py`.

## Classification: 2 to 10 labels, nano and atto published

`kogumo_classifier_use()` and `kogumo_classifier_fit()` mirror the
Python classifier: labeled rows become context, probabilities come back
as an `[n, K]` matrix in `classes` order, binary is K = 2. Nano and
atto classification weights are published and download by default
(`tier = "atto"` for the smaller checkpoint); `weights_path=` or
`backend=` override the download.
`kogumo_stub_backend()` is a deterministic wiring stand-in; its numbers
are not kogumo performance.

Classification checkpoint repos are separate from regression. Nano
and atto are live at
`Nanite-Labs/nanites-kogumo-nano-tabular-classification` and
`Nanite-Labs/nanites-kogumo-atto-tabular-classification` (pinned
revisions, `model.safetensors`, 10-class head).

Nano benchmark evidence is pilot only: 3 TabArena classification
datasets, 30 splits each, on the model card. Atto benchmark
evidence is also pilot only: 3 TabArena classification datasets,
30 splits each, context 4096, 4 estimators (anneal log loss
0.0283, MIC 0.4543, blood-transfusion AUC about 0.746, 89/90
paired splits vs RF defaults, model card). The full 38-dataset
TabArena classification run is pending for both tiers; do not
present either pilot as a full benchmark result.

```r
model <- kogumo_classifier_use(X_train, y_train)  # nano download
proba <- predict(model, X_test, type = "prob")
labels <- predict(model, X_test, type = "class")
top <- kogumo_predict_topk(model, X_test, k = 3)

calibrated <- kogumo_calibrate_classifier(model, X_train, y_train)
calibrated$oof_metrics
kogumo_classification_metrics(y_test,
                             predict(calibrated, X_test, type = "prob"))
```

Calibration methods are temperature, vector, and Dirichlet scaling for
multiclass, Platt and isotonic one-vs-rest for binary, with
`method = "auto"` selected by cross-fitted log loss. Calibrate before
`kogumo_threshold_tune()`, `kogumo_decision_curve()`, or
`kogumo_expected_cost_predict()`. Imbalance tools are `class_weight=`,
`balanced_context=`, `kogumo_class_weights()`,
`kogumo_prior_correction()`, and `kogumo_balanced_context()`.

`kogumo_boost_classifier()` is gated by cross-fitted OOF log loss.
Binary uses one logistic hgb.cpp booster with base log-odds as offset;
multiclass uses one logistic booster per class, one-vs-rest,
renormalized by softmax, not a joint softmax booster.
`residual = "self"` swaps trees for kogumo context refits.
`kogumo_ensemble_classifier()` is Caruana selection by OOF log loss or
OvR AUC. `kogumo_conformal_classifier()` plus `kogumo_predict_sets()`
return APS/RAPS sets; coverage is marginal, so report mean set size
and per-class coverage with it.

Training adapters are `kogumo_finetune_classifier()` (cross-entropy,
optional teacher distillation, held-out log-loss selection) and
`kogumo_diet_classifier()` (mixed donor context, held-table log-loss
selection, optional soup). Explainability is
`kogumo_importance_classifier()`, `kogumo_pdp_classifier()`, and
`kogumo_plot_classification_calibration()`. Worked wiring example:
`vignette("classification", package = "kogumo")`.

## Explainability

Context models need their own interpretability: generic SHAP answers
the wrong question half the time when predictions come from labeled
context rows. The native tools return tidy frames (tibble when
installed, data frame otherwise):

```r
# Query scope permutes query columns (what the prediction relies on).
# Context scope permutes the stored context and refits (what the
# learned relationship relies on). Held-out data is preferred for the
# query set; the stored context as query is in-context and optimistic.
importance <- kogumo_importance(model, data = test, scope = "both")

pdp <- kogumo_pdp(model, data = test, feature = "age")
effects <- kogumo_ale(model, data = test, feature = "age")
influence <- kogumo_context_influence(model, new_data = test)
near <- kogumo_nearest_context(model, new_data = test, k = 5)
local <- kogumo_explain(model, new_data = test[1, ])
calibration <- kogumo_calibration(y_test,
                                  predict(model, test, type = "quantile"))
calibration  # coverage by predicted-median group, PIT, pinball
```

Caveats, stated plainly: correlated features split permutation
importance between them. Occlusion contributions are not Shapley
values and need not sum to the prediction. Context influence shows
which context rows move a prediction, it is not causal.

Adapters: `kogumo_dalex()` and `kogumo_iml()` build DALEX and iml
explainers when those packages are installed (Suggests only, with an
informative error otherwise). Worked example:
`vignette("explainability", package = "kogumo")`. Plots: `plot()`
methods on the result classes return ggplot2 figures (ggplot2 in
Suggests only); the frames stay the source of truth.

## Python and R parity

| feature | Python | R |
|---|---|---|
| use / fit (store context, no training) | `KogumoRegressor.use()` / `.fit()` | `kogumo_use()` / `kogumo_fit()` |
| predict quantiles | `predict_quantiles()` | `predict(..., type = "quantile")` |
| fine-tune | `finetune(model, X, y, freeze=...)` | `kogumo_finetune(object, ...)` |
| distillation | `finetune(..., teacher=..., X_unlabeled=...)` | `kogumo_finetune(..., teacher=..., x_unlabeled=...)` |
| stage-3 diet training | `diet_train(model, tables, ...)` / `KogumoRegressor.diet(tables, ...)` | `kogumo_diet(object, tables, ...)` |
| conformal (CQR + Mondrian) | `conformal_cqr()`, `conformal_mondrian()` | `kogumo_conformal_cqr()`, `kogumo_conformal_mondrian()` |
| Caruana ensemble selection | `caruana()` | `kogumo_caruana()` |
| boosting gate + shrinkage | `boost_gate()`, `boost_shrinkage()` | `kogumo_boost_gate()`, `kogumo_boost_shrinkage()` |
| tree residual corrector (vendored hgb.cpp, opt-in) | `ResidualBoostingRegressor(residual_estimator="hgb")`, `HGBRegressor` | `kogumo_boost(residual = "hgb")`, `kogumo_hgb()` |
| readable conformal | `ConformalRegressor` | `kogumo_conformal()` |
| readable ensemble | `CaruanaEnsemble` | `kogumo_ensemble()`, `kogumo_weights()` |
| readable boosting | `ResidualBoostingRegressor` | `kogumo_boost()` |
| out-of-fold predictions | cross-validation over `use()`, inherits estimator count | `kogumo_oof()`, default 8 estimators |
| save adapted weights | `save_checkpoint(model, path)` | `kogumo_save_weights(object, path)` |
| permutation importance | `permutation_importance(scope="query"/"context"/"both")` | `kogumo_importance(scope = ...)` |
| PDP / ALE | `partial_dependence()`, `ale()` | `kogumo_pdp()`, `kogumo_ale()` |
| context influence / nearest context | `context_influence()`, `nearest_context()` | `kogumo_context_influence()`, `kogumo_nearest_context()` |
| local explanation (occlusion) | `explain_prediction()` | `kogumo_explain()` |
| calibration report | `calibration_report()` | `kogumo_calibration()` |
| explainability adapters | `shap_predict_fn()`, sklearn inspection | `kogumo_dalex()`, `kogumo_iml()` (Suggests) |
| explainability plots | `plot_importance()`, `plot_pdp()`, `plot_ale()`, `plot_calibration()`, `plot_explanation()`, `plot_context_influence()` (plotnine, viz extra) | `plot()` methods on result classes (ggplot2, Suggests) |
| classification use / fit, probabilities, top-k | `KogumoClassifier.use()` / `.fit()`, `.predict_proba()`, `.predict_topk()` | `kogumo_classifier_use()` / `kogumo_classifier_fit()`, `predict(..., type = "prob")`, `kogumo_predict_topk()` |
| classification calibration and metrics | `CalibratedClassifier`, `classification_metrics()` | `kogumo_calibrate_classifier()`, `kogumo_classification_metrics()` |
| classification boosting, ensemble, sets | `LogOddsBoostingClassifier`, `CaruanaClassifier`, `ConformalClassifier` | `kogumo_boost_classifier()`, `kogumo_ensemble_classifier()`, `kogumo_conformal_classifier()` |
| classification training | `finetune_classifier()`, `diet_classifier()` | `kogumo_finetune_classifier()`, `kogumo_diet_classifier()` |
| experiment loop harness | `start_experiment_session()`, `record_experiment()`, `write_experiment_report()` | `kogumo_experiment_session()`, `kogumo_record_experiment()`, `kogumo_experiment_report()` |
| bundled agent skills | `install_skills()`, `skills_path()` | `kogumo_install_skills()`, `kogumo_skills_path()` |

Quantile column arguments are 1-based here (`lower = 10, upper = 90`
for p10/p90) and 0-based in Python (`lower=9, upper=89`);
classification class codes are likewise 1-based here and 0-based in
Python. Defaults already encode this in both packages.

## Design

- Weights as safetensors, downloaded once, cached. Zepto is under
  1 MB; the whole ladder is under 30 MB. Parameter names mirror the
  Python checkpoint exactly and loading verifies the name set.
- Attention is chunked over query rows so 8192-row contexts fit in
  memory on CPU.
- Extensions are native R arithmetic on out-of-fold predictions.
  They never needed Python; only the core model did, and the
  translation removes that. The readable layer
  (`kogumo_oof()` / `kogumo_conformal()` / `kogumo_ensemble()` /
  `kogumo_boost()`) is S3 over those cores, tidymodels-shaped
  (`.pred`, `.pred_lower`, `.pred_upper`) with no hard tidymodels,
  tibble, or generics dependency, and no `tidy()` / `glance()`
  generics defined.
- Split strategy is a first-class concern wherever selection or
  calibration uses folds: stratified for iid tables, blocked for
  temporal data. Stratified folds leak regime neighbors on time
  series and will mislead selection.
- Estimator randomization (sign flips, column shuffles) uses R's
  RNG. Seed with the seed argument for reproducibility. It does not
  reproduce Python's random draws; the backbone math matches, the
  ensemble randomization is statistically equivalent, not identical.

## License

Apache-2.0, code and weights. Architecture adapted from NVIDIA
structured-data-models (Apache-2.0); see inst/COPYRIGHTS and the
repository NOTICE at the metarepo root.
