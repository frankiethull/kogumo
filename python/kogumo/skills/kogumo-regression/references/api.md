# API cheatsheet

Python and R expose the same feature surface. Names below are the
exported public API; when in doubt, inspect the installed package
(`dir(kogumo)` in Python, `getExportedValue` / help pages in R)
rather than guessing.

## Install

```bash
pip install "kogumo @ git+https://github.com/frankiethull/kogumo.git#subdirectory=python"
```

```r
remotes::install_github("frankiethull/kogumo", subdir = "r")
```

Not yet on PyPI. Weights download from Hugging Face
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
    tier="atto",            # micro nano pico femto atto zepto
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
boosted                      # print verdict explains refusal
predict(boosted, new_data = test, type = "median")

oof <- kogumo_oof(y ~ ., data = train, tier = "atto",
                  folds = 5, blocked = TRUE)   # honest OOF frame
```

Low-level cores: `caruana`, `boost_gate`, `boost_shrinkage`
(Python); `kogumo_caruana`, `kogumo_boost_gate`,
`kogumo_boost_shrinkage` (R).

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
    epochs=75, iters_per_epoch=10, lr=1e-6,
    freeze="none",           # none, head, icl, lora
    loss_type="pinball",     # or "mse"
    teacher=None,            # larger-tier model for distillation
    X_unlabeled=None,        # semi-supervised rows, needs teacher
    seed=0,
)
history["best_val_rmse"]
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
(`epochs = 75`, `iters_per_epoch = 10`, `lr = 1e-6`). Best
validation weights are restored on return in both languages.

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
