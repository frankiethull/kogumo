# Kogumo: a suite of little Kumo tabular foundation models

Nano-scale tabular foundation models for **regression** and
**classification up to 10 labels**, shrunk from NVIDIA's KumoTabular
down to **0.18M to 3.67M parameters**. Regression tiers predict 99
quantiles in a single in-context forward pass, no per-dataset training.
Nano and atto classification weights are published and download by
default. Code and checkpoint weights are
Apache-2.0. Weights were trained from scratch on synthetic data;
upstream Kumo weights are not redistributed.

This repository is a metarepo with two implementations:

- [`python/`](python/README.md): the Python package, complete.
- [`r/`](r/README.md): the R package, a full translation to torch for R,
  no Python and no reticulate. Complete, parity-tested against Python
  (max quantile difference under 1e-5 per tier).

Both packages expose the same feature surface, including classification
calibration and conformal sets, fine-tuning, stage-3 diet training on a
family of related tables, distillation, the post-hoc extensions
(conformal calibration, Caruana ensemble selection, gated boosting), and
explainability tools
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
| nano-v1.5 | 2.22M | 0.935 | 10/13 wins (0.929 at 8 estimators, context 4096; 0.907 at context 16384, 12/13) |
| pico | 0.72M | 0.974 | 8/13 wins |
| femto | 0.40M | 1.017 | 7/13 wins |
| atto (distilled) | 0.35M | 0.985 | 0.948 at recommended 8 estimators, context 16384 |
| zepto (distilled) | 0.18M | 1.025 | 1.000 at recommended 8 estimators, context 8192 |

## Python

Install from PyPI:

```bash
pip install kogumo
```

Or from source, straight from this repository:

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
Hugging Face for all seven tiers and downloaded and cached on first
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
`vignette("finetune-distill", package = "kogumo")`,
`vignette("explainability", package = "kogumo")`,
`vignette("classification", package = "kogumo")`, and
`vignette("diet", package = "kogumo")`.

## Classification: 2 to 10 labels, nano and atto published

Classification uses the same shrunk Kumo Tabular Small backbone with
the upstream 10-class head. Binary is K = 2, not a separate API. The
nano and atto classification checkpoints are published at
`Nanite-Labs/nanites-kogumo-nano-tabular-classification` and
`Nanite-Labs/nanites-kogumo-atto-tabular-classification` (pinned
revisions, `model.safetensors`, 10-class head) and download by
default in both languages; classification weights cache separately
from regression weights and never fall back to them. The stub
backend in examples and tests is a deterministic wiring stand-in;
its numbers are not kogumo performance.

Nano benchmark evidence is pilot only: 3 TabArena classification
datasets, 30 splits each, on the model card. Atto benchmark evidence is also pilot only: 3 TabArena
classification datasets, 30 splits each, context 4096, 4 estimators
(anneal log loss 0.0283, MIC 0.4543, blood-transfusion AUC about
0.746, 89/90 paired splits vs RF defaults, model card). The full
38-dataset TabArena classification run is pending for both tiers;
do not present either pilot as a full benchmark result.

Python:

```python
from kogumo import (CalibratedClassifier, ConformalClassifier,
                    KogumoClassifier, LogOddsBoostingClassifier,
                    StubClassifierBackend)

base = KogumoClassifier()  # nano weights download on first use
calibrated = CalibratedClassifier(base).fit(X_train, y_train)
proba = calibrated.predict_proba(X_test)       # [n, K], K <= 10
labels = calibrated.predict(X_test)
top_labels, top_proba = calibrated.predict_topk(X_test, k=3)
```

Pass `checkpoint=` for a local safetensors or .pt file, or
`backend=StubClassifierBackend()` for offline wiring. R mirrors
this with `kogumo_classifier_use()`, `predict(..., type = "prob")`,
`kogumo_predict_topk()`, and `weights_path=` for a local
safetensors checkpoint.

The helpers include OOF probability calibration (temperature, vector,
Dirichlet, Platt, isotonic), reliability/ECE/Brier/log-loss reporting,
Caruana selection by log loss or OvR AUC, APS/RAPS conformal sets,
binary threshold and decision-curve tools, multiclass expected-cost
decisions, class weights, prior correction, balanced context,
permutation importance, class-probability PDP, reliability plots,
cross-entropy fine-tuning and distillation, and stage-3 diet training
with mixed donor context and held-table log-loss selection.

Log-odds boosting design, stated plainly: binary uses one logistic
hgb.cpp booster with base log-odds as offset; multiclass uses one
logistic booster per class, one-vs-rest, renormalized by softmax. It
is not a joint softmax booster. Correctors are cross-fitted and the
gate scores OOF log loss; a closed gate means base predictions alone.
Runnable wiring example: `python/examples/classification.py`. R:
`vignette("classification", package = "kogumo")`.

## Stage-3 diet training: specialize to a family of tables

Fine-tuning adapts a checkpoint to one table. A stage-3 diet
continues training it on many related tables that share a schema
(stations in a bike-share system, survey areas in a census
release, stores in a retail chain), so it specializes to that
family while staying an in-context model for new tables from the
same family. Use it when you have tens of tables at minimum
(hundreds is better) and will predict on new tables from the same
family. For one table, use fine-tuning; for a handful of tables,
stay zero-shot and spend context first.

Recommended setup, the defaults in both languages: full
fine-tuning at `lr=1e-4` for `steps=450`, `context_size=1024`,
`query_size=256`, mixed donor context (`donor_frac=0.5`),
validation on whole held-out tables (`val_table_frac=0.2`, or
pass `validation_tables` explicitly), selection by normalized
pinball on those tables, evaluated every 50 steps. Mixed donor
context is the mechanism that makes static per-table specs
(coordinates, capacity, region codes) usable: a spec column is
constant inside one table and carries no signal there, so each
training episode fills half the context with donor blocks from
other tables and the spec varies inside the context. Declare
those columns with `static_cols`. Optional `n_seeds > 1` trains
several seeds and weight-averages them (model soup);
`temporal=True` (R: `temporal = TRUE`) samples contiguous
context blocks followed by the query block for time-ordered
tables.

Python:

```python
from kogumo import KogumoRegressor

model = KogumoRegressor(tier="zepto", num_estimators=8)
# tables: list of DataFrames sharing a schema, each with "target".
# validation_tables: whole tables held out, never trained on.
model.diet(tables, target="target",
           validation_tables=validation_tables,
           static_cols=["capacity", "latitude", "longitude"])
print(model.diet_history_["initial_val_pinball"],
      model.diet_history_["best_val_pinball"],
      model.diet_history_["best_step"])
model.use(X_new_table, y_new_table)   # context from a new table
pred = model.predict(X_query)
```

The low-level form is `diet_train(model, tables, ...)` on a
`NanoKumoTabular` checkpoint, returning `(model, history)`;
persist adapted weights with `save_checkpoint(model, path)`.

R:

```r
library(kogumo)

base <- kogumo_use(target ~ ., data = tables[[1]], tier = "zepto",
                   num_estimators = 8)
adapted <- kogumo_diet(base, tables = tables, target = "target",
                       validation_tables = validation_tables,
                       static_cols = c("capacity", "latitude",
                                       "longitude"))
adapted$diet_history$initial_val_pinball
adapted$diet_history$best_val_pinball
kogumo_save_weights(adapted, "kogumo-zepto-diet.safetensors")

# New table: reload the adapted weights with its own context.
new_fit <- kogumo_use(target ~ ., data = new_table, tier = "zepto",
                      num_estimators = 8,
                      weights_path = "kogumo-zepto-diet.safetensors")
predict(new_fit, new_data = query, type = "quantile")
```

Evidence, stated plainly. Two public test families, whole groups
held out so no table in validation or test was trained on:

- Bike-share stations, held-out city: held-out-table pinball
  improved from 0.3246 to 0.3162 (zepto) and from 0.3241 to 0.3175
  (atto). The aggregate total over the whole held-out city did not
  improve, and static spec columns tied a no-specs ablation.
- Census survey areas, held-out states: zepto pinball went from
  0.1764 (base checkpoint) to 0.1737 at the recommended dose
  (mean of 3 seeds, sd 0.0001), and the 3-seed soup reached
  0.1735. A gentle dose (`lr=2e-6`) reached only 0.1759, roughly
  50x under-dosed; `lr=1e-3` broke the checkpoint. LoRA and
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

Single-table fine-tuning defaults also changed in this release:
`lr` is now 1e-5 in both languages (1e-6 was far too gentle),
and checkpoint selection defaults to pinball
(`val_metric="pinball"`, R `val_metric = "pinball"`), with RMSE
still available. The strong dose above is validated for
many-table diet training, not for single-table fine-tuning.
Runnable smoke example: `python/examples/diet.py` (synthetic
family, random-init zepto, few steps, labeled as a smoke test).
Worked R version: `vignette("diet", package = "kogumo")`.

## For agents

This repo ships usage-facing agent skills that teach an agent
harness (Hermes, Codex, Claude, Muse, OpenCode, or any harness that
reads the general standard) how to work with kogumo:

- [`.agents/skills/kogumo-regression/`](.agents/skills/kogumo-regression/SKILL.md):
  solve regression problems, 99 quantiles, conformal intervals.
- [`.agents/skills/kogumo-classification/`](.agents/skills/kogumo-classification/SKILL.md):
  solve classification problems up to 10 labels, calibrated
  probabilities, conformal sets.
- [`.agents/skills/kogumo-experiments/`](.agents/skills/kogumo-experiments/SKILL.md):
  run the full experiment loop and report the best experiment:
  frame the task, lock the validation split, dumb baseline, tier
  sweep, feature-engineering ideas one at a time, self vs hgb gated
  boosting, tier and boosted ensembles, calibration and conformal
  intervals or sets, leaderboard, facts-backed report. The harness
  behind it (`start_experiment_session()` in Python,
  `kogumo_experiment_session()` in R) locks the split by
  fingerprint, refuses records scored on other rows, enforces an
  optional experiment budget, and generates `leaderboard.md` and
  `report_facts.json` from the log.

Two ways in. Looking at this repo: tell your agent to read
[AGENTS.md](AGENTS.md) and `.agents/skills/*/SKILL.md`, then run
the loop. In your own project: install the package and copy the
bundled skills in, version-matched to the API:

```bash
pip install kogumo
```

```python
import kogumo
kogumo.install_skills()   # copies into ./.agents/skills/
```

```r
kogumo::kogumo_install_skills()   # copies into ./.agents/skills/
```

One-line prompt to paste into an agent:

```text
Install kogumo (pip install kogumo, or the R package from this
repo), run install_skills() / kogumo_install_skills() to copy the
bundled skills into ./.agents/skills/, read the kogumo-experiments
skill, and run its experiment loop on my table, reporting the best
experiment from report_facts.json.
```

Trust, plainly: weights download once from Hugging Face and cache
locally, inference runs on your machine, and your table never
leaves it. Maintainer rules for agents working in this repo live
in [AGENTS.md](AGENTS.md). One general standard only: root
`AGENTS.md` plus `.agents/skills/`, no vendor adapter files.

## Python and R parity

| feature | Python | R |
|---|---|---|
| use / fit (store context, no training) | `KogumoRegressor.use()` / `.fit()` | `kogumo_use()` / `kogumo_fit()` |
| predict quantiles | `KogumoRegressor.predict_quantiles()` | `predict(..., type = "quantile")` |
| fine-tune | `finetune(model, X, y, freeze=...)` | `kogumo_finetune(object, ...)` |
| distillation | `finetune(..., teacher=..., X_unlabeled=...)` | `kogumo_finetune(..., teacher=..., x_unlabeled=...)` |
| stage-3 diet training | `diet_train(model, tables, ...)` / `KogumoRegressor.diet(tables, ...)` | `kogumo_diet(object, tables, ...)` |
| conformal, readable | `ConformalRegressor` | `kogumo_conformal()` |
| ensemble, readable | `CaruanaEnsemble` | `kogumo_ensemble()` |
| boosting, readable | `ResidualBoostingRegressor` | `kogumo_boost()` |
| out-of-fold predictions | `cv=` on the wrappers, inherits estimator count | `kogumo_oof()`, default 8 estimators |
| conformal core (CQR + Mondrian) | `conformal_cqr()`, `conformal_mondrian()` | `kogumo_conformal_cqr()`, `kogumo_conformal_mondrian()` |
| Caruana core | `caruana()` | `kogumo_caruana()` |
| boosting core (gate + shrinkage) | `boost_gate()`, `boost_shrinkage()` | `kogumo_boost_gate()`, `kogumo_boost_shrinkage()` |
| tree residual corrector (vendored hgb.cpp, opt-in) | `ResidualBoostingRegressor(residual_estimator="hgb")`, `HGBRegressor` | `kogumo_boost(residual = "hgb")`, `kogumo_hgb()` |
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

Indexing differences to know: quantile column arguments are 0-based in
Python (`lower=9, upper=89` for p10/p90) and 1-based in R
(`lower = 10, upper = 90`); classification class codes are likewise
0-based in Python and 1-based in R. Defaults already encode this.

## Source and relationship to Kumo

Kogumo is a little sibling of NVIDIA's KumoTabular: same two-stage design
(interleaved column/row table encoder, in-context transformer, quantile
or 10-class classification head), shrunk to nano scale. Architecture and adapted code come from
[NVIDIA/structured-data-models](https://github.com/NVIDIA/structured-data-models),
Apache-2.0; see [NOTICE](NOTICE) for attribution and the change list.

## License

Apache-2.0 for code and checkpoint weights. See [LICENSE](LICENSE).
