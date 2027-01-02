# API cheatsheet

Python and R expose the same feature surface. Names below are the
exported public API; when in doubt, inspect the installed package
(`dir(kogumo)` in Python, `getExportedValue` / help pages in R)
rather than guessing.

## Install

```bash
pip install kogumo
```

```r
remotes::install_github("frankiethull/kogumo", subdir = "r")
```

Weights download from Hugging Face
(`Nanite-Labs/nanites-kogumo-<tier>-tabular`) on first use and
cache locally. This skill ships inside both packages:
`kogumo.install_skills()` in Python and `kogumo_install_skills()`
in R copy it into a project's `.agents/skills/`;
`kogumo.skills_path()` / `kogumo_skills_path()` return the bundled
location.

## Core prediction

Python:

```python
from kogumo import KogumoRegressor, TIERS

model = KogumoRegressor(
    tier="atto",            # micro nano nano-v1.5 pico femto atto zepto
    num_estimators=8,       # recipe variants averaged
    context_size=None,      # None: per-tier cap (atto 16384)
    random_state=0,
    checkpoint=None,        # local checkpoint path override
    point_prediction="median",
)
model.use(X_train, y_train)        # == fit(), stores context
pred = model.predict(X_test)       # median (or mean if configured)
q = model.predict_quantiles(X_test)  # [n, 99], levels 0.01..0.99
model.n_context_                   # context rows kept after cap
```

Numerical columns only; X may be a DataFrame or ndarray; NaN in X
allowed. Clone and cross-validation safe, works in sklearn
pipelines and `cross_val_score` with a splitter you choose.

R:

```r
library(kogumo)
kogumo_tiers()

model <- kogumo_use(y ~ ., data = train, tier = "atto",
                    num_estimators = 8, seed = 0)
# matrix interface: kogumo_use(x_matrix, y_vector, tier = "atto")
predict(model, new_data = test, type = "median")    # q050
predict(model, new_data = test, type = "numeric")   # mean of quantiles
predict(model, new_data = test, type = "quantile")  # q001..q099 matrix
```

`kogumo_fit()` is the exact alias of `kogumo_use()`. Features must
be numeric; the formula interface builds a model matrix, so factor
columns become dummies through `model.matrix`.

## Conformal intervals

Python:

```python
from kogumo import ConformalRegressor

cal = ConformalRegressor(
    estimator=None,          # None: default KogumoRegressor
    alpha=0.2,               # nominal coverage 1 - alpha
    method="cqr",            # or "mondrian"
    calibration_size=0.2,    # held out from the fit data
    n_groups=5,              # Mondrian groups
    random_state=0,
).use(X_train, y_train)
lo, hi = cal.predict_interval(X_test)
cal.correction_              # CQR correction; corrections_ Mondrian
cal.raw_cal_coverage_        # uncalibrated coverage on calibration rows
```

R:

```r
cal <- model |> kogumo_conformal(calibration = cal_data, alpha = 0.2,
                                 method = "cqr")   # or "mondrian"
predict(cal, new_data = test, type = "interval")
```

Without `calibration`, R splits the stored context; supplying a
deployment-matched calibration set is better. Low-level cores for
your own quantile matrices: `conformal_cqr`, `conformal_mondrian`
(Python), `kogumo_conformal_cqr`, `kogumo_conformal_mondrian` (R).
Quantile column arguments are 0-based in Python, 1-based in R.

## Ensembles and gated boosting

Python:

```python
from kogumo import CaruanaEnsemble, ResidualBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit

ens = CaruanaEnsemble(
    [("atto", KogumoRegressor(tier="atto", random_state=0)),
     ("zepto", KogumoRegressor(tier="zepto", random_state=0)),
     ("ridge", ridge_pipeline)],
    cv=5,                    # int, or a splitter; blocked for temporal
).fit(X_train, y_train)
ens.weights_                 # selection weights per candidate
ens.predict(X_test)
ens.predict_quantiles(X_test)

boosted = ResidualBoostingRegressor(
    estimator=KogumoRegressor(tier="atto", random_state=0),
    cv=TimeSeriesSplit(n_splits=5),   # example: temporal data
    # residual_estimator="hgb",      # opt-in tree corrector
).fit(X_train, y_train)
boosted.gate_                # verdict: did the gate allow boosting?
boosted.shrinkage_
boosted.predict(X_test)      # base prediction when gate refused
```

R:

```r
ens <- list(atto = fit_atto, zepto = fit_zepto, micro = fit_micro) |>
  kogumo_ensemble(folds = 5, blocked = FALSE)  # blocked=TRUE temporal
kogumo_weights(ens)
predict(ens, new_data = test, type = "median")

boosted <- model |> kogumo_boost(folds = 5, blocked = FALSE)
# boosted <- model |> kogumo_boost(folds = 5, residual = "hgb")
boosted                      # print verdict explains refusal
predict(boosted, new_data = test, type = "median")

oof <- kogumo_oof(y ~ ., data = train, tier = "atto",
                  folds = 5, blocked = TRUE,
                  num_estimators = 8)   # honest OOF frame, default 8
```

Boosting OOF estimators are held constant by default in both
languages: `oof_num_estimators=None` (Python) /
`oof_num_estimators = NULL` (R) inherits the fit count. A smaller
value is an explicit speed approximation for the base OOF pass
only, recorded on the fit (`oof_num_estimators_` /
`oof_num_estimators`); residuals, gate, and shrinkage then describe
the reduced predictor while prediction keeps the full count.
Evidence covers the hgb corrector only. Report both counts
whenever the opt-in is used.

Low-level cores: `caruana`, `boost_gate`, `boost_shrinkage`
(Python); `kogumo_caruana`, `kogumo_boost_gate`,
`kogumo_boost_shrinkage` (R). Tree corrector directly:
`HGBRegressor` (Python), `kogumo_hgb()` (R), identical defaults
(max_iter 200, learning_rate 0.06, max_leaf_nodes 31), squared
loss, numeric only.

## Fine-tuning and distillation

Last rung, not first. See SKILL.md escalation ladder.

Python works on the low-level model object:

```python
from kogumo import NanoKumoTabular, finetune, save_checkpoint

model = NanoKumoTabular.from_pretrained(
    "Nanite-Labs/nanites-kogumo-atto-tabular", "model.pt",
    config="atto", device="cpu")
model, history = finetune(
    model, X, y,
    epochs=75, iters_per_epoch=10, lr=1e-5,
    freeze="none",           # none, head, icl, lora
    loss_type="pinball",     # or "mse"
    val_metric="pinball",    # checkpoint selection; or "rmse"
    teacher=None,            # larger-tier model for distillation
    X_unlabeled=None,        # semi-supervised rows, needs teacher
    seed=0,
)
history["best_val_pinball"], history["best_val_rmse"]
save_checkpoint(model, "adapted.pt")
```

R:

```r
adapted <- kogumo_finetune(model, freeze = "none", seed = 0)
# defaults to the stored context; or pass x = , y = explicitly
adapted$finetune_history
kogumo_save_weights(adapted, "adapted.safetensors")
```

Check `help(kogumo_finetune)` and the finetune-distill vignette for
the full argument list before use; defaults mirror Python
(`epochs = 75`, `iters_per_epoch = 10`, `lr = 1e-5`,
`val_metric = "pinball"`). The `lr` default was raised from
1e-6, which was far too gentle to move the checkpoint; pinball
selection is the default because RMSE selection can improve
point error while quantile quality worsens. Both validation
metrics are recorded in the history either way. Best validation
weights are restored on return in both languages. LoRA
(`freeze="lora"` / `freeze = "lora"`, lr around 1e-3) merges
back into plain layers on return, and direct readers of a
wrapped layer's weight or bias see the merged weight and base
bias during training.

## Stage-3 diet training

Many related tables, one schema, deployment on new tables from
the same family. Defaults identical in both languages: full
fine-tuning, `lr=1e-4`, `steps=450`, `context_size=1024`,
`query_size=256`, `donor_frac=0.5`, `val_table_frac=0.2`,
`eval_every=50`, `seed=0`, `n_seeds=1`, `temporal=False`.
Mixed donor context (`donor_frac`) makes static per-table spec
columns vary inside the context so they can be learned;
declare them with `static_cols`. Whole tables are held out for
validation and selection is normalized pinball on those
tables. `n_seeds > 1` weight-averages seeds (model soup).
`temporal=True` for time-ordered tables. See SKILL.md for when
to use it, evidence, and kill criteria.

Python:

```python
from kogumo import KogumoRegressor, NanoKumoTabular, diet_train
from kogumo import DIET_DEFAULTS, save_checkpoint

# Estimator form. tables: DataFrames with the target column,
# or (X, y) tuples, all sharing one schema.
model = KogumoRegressor(tier="zepto", num_estimators=8)
model.diet(tables, target="target",
           validation_tables=validation_tables,  # whole tables
           static_cols=["capacity", "latitude", "longitude"],
           lr=1e-4, steps=450, context_size=1024, query_size=256,
           donor_frac=0.5, val_table_frac=0.2, eval_every=50,
           seed=0, n_seeds=1, temporal=False)
model.diet_history_["initial_val_pinball"]
model.diet_history_["best_val_pinball"]   # and ["best_step"]
model.diet_history_["soup_val_pinball"]   # None unless n_seeds > 1
model.use(X_new_table, y_new_table)

# Low-level form, same defaults, returns (model, history).
base = NanoKumoTabular.from_pretrained(
    "Nanite-Labs/nanites-kogumo-zepto-tabular", "model.pt",
    device="cpu")
base, history = diet_train(base, tables, target="target",
                           validation_tables=validation_tables,
                           static_cols=["capacity"])
save_checkpoint(base, "kogumo-zepto-diet.pt")
print(DIET_DEFAULTS)
```

R:

```r
library(kogumo)

base <- kogumo_use(target ~ ., data = tables[[1]], tier = "zepto",
                   num_estimators = 8)
# tables: list of data frames with the target column, or
# list(x = , y = ) elements, all sharing one schema.
adapted <- kogumo_diet(
  base, tables = tables, target = "target",
  validation_tables = validation_tables,  # whole tables
  static_cols = c("capacity", "latitude", "longitude"),
  lr = 1e-4, steps = 450, context_size = 1024, query_size = 256,
  donor_frac = 0.5, val_table_frac = 0.2, eval_every = 50,
  seed = 0, n_seeds = 1, temporal = FALSE)
adapted$diet_history$initial_val_pinball
adapted$diet_history$best_val_pinball   # and $best_step
adapted$diet_history$soup_val_pinball   # NULL unless n_seeds > 1
kogumo_save_weights(adapted, "kogumo-zepto-diet.safetensors")
new_fit <- kogumo_use(target ~ ., data = new_table, tier = "zepto",
                      num_estimators = 8,
                      weights_path = "kogumo-zepto-diet.safetensors")
predict(new_fit, new_data = query, type = "quantile")
```

History fields in both languages: `val_steps`, `val_pinball`,
`best_val_pinball`, `best_step`, `initial_val_pinball`,
`seed_histories`, `soup_val_pinball`, and `config` (including
train and validation table counts). Worked versions:
`python/examples/diet.py` (synthetic smoke test, random-init
zepto, few steps) and `vignette("diet", package = "kogumo")`.

## Explainability

Python: `permutation_importance(model, X, y, scope="both")`,
`partial_dependence(model, X, feature)`, `ale(model, X, feature)`,
`context_influence(model, X)`, `nearest_context(model, X, k=5)`,
`explain_prediction(model, x_row)`,
`calibration_report(y, quantiles)`, `shap_predict_fn(model)`.
Plots via the viz extra: `plot_importance`, `plot_pdp`, `plot_ale`,
`plot_calibration`, `plot_explanation`, `plot_context_influence`.

R: `kogumo_importance(model, data = test, scope = "both")`,
`kogumo_pdp(model, data, feature)`, `kogumo_ale(model, data,
feature)`, `kogumo_context_influence(model, new_data)`,
`kogumo_nearest_context(model, new_data, k = 5)`,
`kogumo_explain(model, new_data = test[1, ])`,
`kogumo_calibration(y, quantiles)`, adapters `kogumo_dalex()` and
`kogumo_iml()` (Suggests), `plot()` methods on result classes
(ggplot2, Suggests).

Importance is not causal; local explanations are occlusion, not
Shapley values. See pitfalls.md.
