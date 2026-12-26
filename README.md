# Kogumo: a suite of little Kumo tabular foundation models

Nano-scale tabular foundation models for **regression**, shrunk from NVIDIA's
KumoTabular down to **0.18M to 3.67M parameters**. Each tier predicts 99
quantiles of the target in a single in-context forward pass, no per-dataset
training. Code and checkpoint weights are Apache-2.0. Weights were trained
from scratch on synthetic data; upstream Kumo weights are not redistributed.

This repository is a metarepo with two implementations:

- [`python/`](python/README.md): the Python package, complete.
- [`r/`](r/README.md): the R package, a full translation to torch for R,
  no Python and no reticulate. Complete, parity-tested against Python
  (max quantile difference under 1e-5 per tier).

Both packages expose the same feature surface, including fine-tuning,
distillation, the post-hoc extensions (conformal calibration, Caruana
ensemble selection, gated residual boosting), and explainability tools
built for context models (query vs context permutation importance,
PDP/ALE, context influence, local occlusion, calibration reports, with plotnine plots in
Python and ggplot2 plot methods in R, both optional).
See the parity table below.

Checkpoints live on Hugging Face:
[Little Kumo collection](https://huggingface.co/collections/Nanite-Labs/little-kumo-nano-tabular-foundation-models)
(`Nanite-Labs/nanites-kogumo-<tier>-tabular`).

## Tiers

TabArena regression subset, 13 datasets / 222 splits. Geo-mean RMSE ratio
vs RandomForest-default, lower is better, RF = 1.000.

| tier | params | geo vs RF | notes |
|---|---|---|---|
| micro | 3.67M | 0.942 | 10/13 wins |
| nano | 2.22M | 0.943 | 10/13 wins |
| pico | 0.72M | 0.974 | 8/13 wins |
| femto | 0.40M | 1.017 | 7/13 wins |
| atto (distilled) | 0.35M | 0.985 | 0.948 at recommended 8 estimators, context 16384 |
| zepto (distilled) | 0.18M | 1.025 | 1.000 at recommended 8 estimators, context 8192 |

## Python

Not yet on PyPI. Install from this repository:

```bash
pip install "kogumo @ git+https://github.com/frankiethull/kogumo.git#subdirectory=python"
```

CPU-only users can install the CPU build of torch first to avoid the
multi-GB CUDA stack: `pip install torch --index-url
https://download.pytorch.org/whl/cpu`, then the command above.

```python
from kogumo import KogumoRegressor

model = KogumoRegressor(tier="zepto", num_estimators=8)
model.use(X_train, y_train)            # fit() is the same operation
pred = model.predict(X_test)           # median of 99 quantiles
q = model.predict_quantiles(X_test)    # [n_test, 99], levels 0.01..0.99
```

Extensions have readable scikit-learn wrappers, clone and pipeline
safe, with `use()` aliases:

```python
from kogumo import ConformalRegressor, CaruanaEnsemble, ResidualBoostingRegressor

cal = ConformalRegressor(alpha=0.2, method="mondrian").use(X_train, y_train)
lo, hi = cal.predict_interval(X_test)

ens = CaruanaEnsemble([KogumoRegressor(tier=t) for t in ("micro", "atto", "zepto")], cv=5)
ens.fit(X_train, y_train)
ens.weights_
```

Explainability is native and context-aware:

```python
from kogumo import permutation_importance, explain_prediction, calibration_report

# scope="query": permute query columns. scope="context": permute the
# stored context and refit. Different questions, both reported.
importance = permutation_importance(model, X_test, y_test, scope="both")
local = explain_prediction(model, X_test.iloc[[0]])  # occlusion, not Shapley
report = calibration_report(y_test, model.predict_quantiles(X_test))
```

Fine-tuning, distillation, and the low-level extension functions
(`conformal_cqr`, `caruana`, `boost_gate`, and friends) are covered in
[python/README.md](python/README.md), with runnable examples in
`python/examples/` (including a fine-tune and distillation notebook
and an explainability worked example).

Full guide, fine-tuning, and caveats: [python/README.md](python/README.md).

## R

Complete and parity-tested against Python. Install from this
repository:

```r
# install.packages("remotes")
remotes::install_github("frankiethull/kogumo", subdir = "r")
```

Full backbone and inference recipe in native R torch, plus
fine-tuning with optional teacher distillation, Caruana ensemble
selection, gated residual boosting, and CQR and Mondrian conformal
calibration. Weights load as safetensors, published on
Hugging Face for all six tiers and downloaded and cached on first
use; weights_path is an optional local override. First use of torch
downloads libtorch via `torch::install_torch()`.

```r
library(kogumo)

# No parameters are trained; use() hands the pretrained model
# context rows. kogumo_fit() is the same operation.
model <- kogumo_use(y ~ ., data = train, tier = "zepto",
                    num_estimators = 8)
predict(model, new_data = test, type = "numeric")
q <- predict(model, new_data = test, type = "quantile")  # q001..q099
```

Extensions have pipe-friendly wrappers over the same cores, no
tidymodels dependency:

```r
cal <- model |> kogumo_conformal(calibration = cal_data, alpha = 0.2,
                                 method = "mondrian")
predict(cal, new_data = test, type = "interval")

ens <- list(micro = fit_micro, atto = fit_atto, zepto = fit_zepto) |>
  kogumo_ensemble()
kogumo_weights(ens)
```

Explainability mirrors Python, tidy frames out:

```r
importance <- kogumo_importance(model, data = test, scope = "both")
local <- kogumo_explain(model, new_data = test[1, ])
calibration <- kogumo_calibration(y_test,
                                  predict(model, test, type = "quantile"))
```

Full guide and status: [r/README.md](r/README.md). Worked examples
ship as vignettes: `vignette("extensions", package = "kogumo")`,
`vignette("finetune-distill", package = "kogumo")`, and
`vignette("explainability", package = "kogumo")`.

## For agents

This repo ships a usage-facing agent skill,
[`.agents/skills/kogumo-regression/`](.agents/skills/kogumo-regression/SKILL.md),
that teaches an agent harness how to solve regression problems with
kogumo: tier choice, context semantics, honest evaluation, conformal
intervals, ensembling, gated boosting, fine-tuning limits, and
explainability. The same skill ships inside both installed
packages, version-matched to the API. Install it into your project
once and your harness knows how to use kogumo:

```python
import kogumo
kogumo.install_skills()   # copies into ./.agents/skills/
```

```r
kogumo::kogumo_install_skills()   # copies into ./.agents/skills/
```

Maintainer rules for agents working in this repo live in
[AGENTS.md](AGENTS.md). One general standard only: root `AGENTS.md`
plus `.agents/skills/`, no vendor adapter files.

## Python and R parity

| feature | Python | R |
|---|---|---|
| use / fit (store context, no training) | `KogumoRegressor.use()` / `.fit()` | `kogumo_use()` / `kogumo_fit()` |
| predict quantiles | `KogumoRegressor.predict_quantiles()` | `predict(..., type = "quantile")` |
| fine-tune | `finetune(model, X, y, freeze=...)` | `kogumo_finetune(object, ...)` |
| distillation | `finetune(..., teacher=..., X_unlabeled=...)` | `kogumo_finetune(..., teacher=..., x_unlabeled=...)` |
| conformal, readable | `ConformalRegressor` | `kogumo_conformal()` |
| ensemble, readable | `CaruanaEnsemble` | `kogumo_ensemble()` |
| boosting, readable | `ResidualBoostingRegressor` | `kogumo_boost()` |
| out-of-fold predictions | `cv=` on the wrappers | `kogumo_oof()` |
| conformal core (CQR + Mondrian) | `conformal_cqr()`, `conformal_mondrian()` | `kogumo_conformal_cqr()`, `kogumo_conformal_mondrian()` |
| Caruana core | `caruana()` | `kogumo_caruana()` |
| boosting core (gate + shrinkage) | `boost_gate()`, `boost_shrinkage()` | `kogumo_boost_gate()`, `kogumo_boost_shrinkage()` |
| save adapted weights | `save_checkpoint(model, path)` | `kogumo_save_weights(object, path)` |
| permutation importance | `permutation_importance(scope="query"/"context"/"both")` | `kogumo_importance(scope = ...)` |
| PDP / ALE | `partial_dependence()`, `ale()` | `kogumo_pdp()`, `kogumo_ale()` |
| context influence / nearest context | `context_influence()`, `nearest_context()` | `kogumo_context_influence()`, `kogumo_nearest_context()` |
| local explanation (occlusion) | `explain_prediction()` | `kogumo_explain()` |
| calibration report | `calibration_report()` | `kogumo_calibration()` |
| explainability adapters | `shap_predict_fn()`, sklearn inspection | `kogumo_dalex()`, `kogumo_iml()` (Suggests) |
| explainability plots | `plot_importance()`, `plot_pdp()`, `plot_ale()`, `plot_calibration()`, `plot_explanation()`, `plot_context_influence()` (plotnine, viz extra) | `plot()` methods on result classes (ggplot2, Suggests) |
| bundled agent skill | `install_skills()`, `skills_path()` | `kogumo_install_skills()`, `kogumo_skills_path()` |

One indexing difference to know: quantile column arguments are
0-based in Python (`lower=9, upper=89` for p10/p90) and 1-based in R
(`lower = 10, upper = 90`). Defaults already encode this in both.

## Source and relationship to Kumo

Kogumo is a little sibling of NVIDIA's KumoTabular: same two-stage design
(interleaved column/row table encoder, in-context transformer, quantile
head), shrunk to nano scale. Architecture and adapted code come from
[NVIDIA/structured-data-models](https://github.com/NVIDIA/structured-data-models),
Apache-2.0; see [NOTICE](NOTICE) for attribution and the change list.

## License

Apache-2.0 for code and checkpoint weights. See [LICENSE](LICENSE).
