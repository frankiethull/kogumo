# Kogumo: a suite of little Kumo tabular foundation models

Nano-scale tabular foundation models for **regression** and
**classification up to 10 labels**, shrunk from NVIDIA's KumoTabular
(arXiv:2611.23001) down to **0.18M to 3.67M parameters**. Regression
tiers predict 99 quantiles in a single in-context forward pass, no
per-dataset training. Nano and atto classification weights are
published and download by default. Tiers: **micro** (3.67M) · **nano** (2.22M) · **nano-v1.5** (2.22M, retrain) ·
**pico** (0.72M) · **femto** (0.40M) · **atto** (0.35M, distilled) ·
**zepto** (0.18M, distilled).

Code Apache-2.0 (see `LICENSE`). Checkpoints Apache-2.0, hosted at
[nanite-labs on Hugging Face](https://huggingface.co/Nanite-Labs)
(`nanites-kogumo-micro-tabular`, `nanites-kogumo-nano-tabular`, `nanites-kogumo-nano-v1.5-tabular`,
`nanites-kogumo-pico-tabular`, `nanites-kogumo-femto-tabular`,
`nanites-kogumo-atto-tabular`, `nanites-kogumo-zepto-tabular`).
Full experiments/tradeoffs: whitepaper in the development repo.

## Source and relationship to Kumo

Kogumo is a **little sibling of NVIDIA's KumoTabular**, the same two-stage
design (interleaved column/row table encoder, in-context transformer,
quantile or 10-class classification head), shrunk to nano scale. Architecture and adapted code come from
[`NVIDIA/structured-data-models`](https://github.com/NVIDIA/structured-data-models)
(paper: [arXiv:2611.23001](https://arxiv.org/abs/2611.23001)), Apache-2.0;
see `NOTICE` for the full attribution and change list. Headline changes:
sizes far below upstream small (micro to zepto ladder), 99 instead of 999
quantiles, leaner inference recipe (100 cols/estimator), HF checkpoint loading
via `from_pretrained`, and distillation-trained atto and zepto tiers. Checkpoint
weights were trained from scratch on synthetic data (Apache-2.0); upstream
Kumo weights are not redistributed.

## Install

Install from PyPI:

```bash
pip install kogumo
```

Or from source, straight from the repository (the Python package lives
in the `python/` subfolder):

```bash
pip install "kogumo @ git+https://github.com/frankiethull/kogumo.git#subdirectory=python"
```

Or from a local clone:

```bash
git clone https://github.com/frankiethull/kogumo.git
pip install -e kogumo/python
```

CPU-only users can install the CPU build of torch first to avoid the
multi-GB CUDA stack that the unpinned torch dependency otherwise pulls:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`,
then run the install command above.

Building from source needs setuptools>=77. The structured-data-models
dependency comes from PyPI (`>=0.4,<0.5`).

For agents: this package bundles usage skills for agent harnesses
(Hermes, Codex, Claude, Muse, OpenCode, or any harness that reads
the general standard): `kogumo-regression`, `kogumo-classification`,
and `kogumo-experiments`, the full experiment loop (locked split,
baseline, tier sweep, feature ideas, self vs hgb gated boosting,
ensembles, conformal, leaderboard, best-experiment report). Run
`kogumo.install_skills()` once in your project to copy them into
`./.agents/skills/`; `kogumo.skills_path()` locates the bundled
copies. Weights download once from Hugging Face and cache locally;
your table never leaves the machine.

## Quickstart

Scikit-learn interface first. `use` and `fit` are the same operation:
no parameters are trained, the labeled rows become in-context examples
for the pretrained checkpoint. `use` is the honest name, `fit` is what
clone, cross_val_score, and pipelines call.

```python
from kogumo import KogumoRegressor

model = KogumoRegressor(tier="zepto", num_estimators=8)
model.use(X_train, y_train)            # or model.fit(X_train, y_train)
pred = model.predict(X_test)           # median of 99 quantiles
q = model.predict_quantiles(X_test)    # [n_test, 99], levels 0.01..0.99
```

X may be a pandas DataFrame or a numpy array, numerical columns only,
NaN in X allowed. Weights download from Hugging Face on first use and
cache locally; pass `checkpoint="path/to/model.pt"` for a local file.
Context is capped per tier (zepto 8192 rows, atto and nano-v1.5 16384, others 4096,
most recent rows kept), override with `context_size=`. See
`examples/quickstart.py` for a complete runnable version (diabetes
dataset).

### Low-level TableTensor interface

The underlying sdm interface remains available for direct context and
query control:

```python
import torch, sdm
from kogumo import NanoKumoTabular

device = "cuda" if torch.cuda.is_available() else "cpu"
model = NanoKumoTabular.from_pretrained("Nanite-Labs/nanites-kogumo-micro-tabular", "model.pt", device=device)
model.eval()

with torch.inference_mode():
    out = model(
        x_context=...,  # sdm.TableTensor of labeled train rows (features only)
        y_context=...,  # sdm.TableTensor of train targets (numerical)
        x_query=...,    # sdm.TableTensor of rows to predict
        num_estimators=8,
    )
q = out.numerical.float().cpu().numpy()   # [n_query, 99] quantiles q001..q099
point_prediction = q.mean(axis=-1)         # or median: np.median(q, axis=-1)
```

## Fine-tuning on your own data

Yes, `kogumo.finetune.finetune(model, X, y, ...)` adapts a published
checkpoint to one labeled dataset (mirrors upstream TabArena fine-tuning
semantics: resampled context/query batches, pinball loss through the model's
own recipe, best-validation weights restored). Defaults: `lr=1e-5`,
`epochs=75 × iters_per_epoch=10`, `context_frac=0.8`, `val_frac=0.2`,
and checkpoint selection by validation pinball
(`val_metric="pinball"`; `val_metric="rmse"` is still available,
and both metrics are recorded in the history). The `lr` default
was raised from 1e-6, which package experiments showed is far too
gentle to move the checkpoint; the validated strong dose
(`lr=1e-4`, 450 steps) is for many-table diet training below, not
single-table fine-tuning. For tiny datasets start with
`freeze="head"` (output head only) or `freeze="icl"` (ICL stack)
and compare against the frozen checkpoint on held-out data. See
`examples/finetune.py`.
Additional techniques: `freeze="lora"` (rank-4 LoRA on ICL MLP Linears,
merged back into the base weights on return; use lr ~1e-3) and
`loss_type="mse"` (point-mean loss instead of pinball). On California
housing (8K pool) LoRA gave roughly half the full-FT gain at similar cost.
Distillation fine-tuning (`teacher=` + optional `X_unlabeled=`) is
implemented for label-scarce regimes; the teacher may be any Kogumo tier
**or upstream KumoTabular itself** (999 to 99 quantile alignment is handled
for you; nano-as-teacher has little headroom over zepto/femto students,
use the largest teacher you can afford). Measured on housing with 500 labels:
nano-teacher distill about  plain FT about  zero-shot (0.578 to 0.582; teacher 0.546),
while Kumo-Small-as-teacher (zero-shot 0.500) gave the best FT variants:
0.5730 (alpha=1, lr 3e-6) → **0.5661 (alpha=3, lr 1e-5)**. Still, at small label
counts inference context size (500 to 8,000 rows: 0.580 to 0.506) mattered more
than the FT recipe. Full FT on large pools remains the strongest FT option.

Persist adapted weights with `save_checkpoint(model, path)`; the file
loads back through `KogumoRegressor(checkpoint=path)` or
`NanoKumoTabular.load_checkpoint(path)`. Worked end to end, with
freeze modes, a nano teacher, and before/after RMSE and coverage, in
`examples/finetune_distill.ipynb`.

## Stage-3 diet training on a family of tables

`diet_train(model, tables, ...)` continues training a checkpoint
on many related tables that share a schema (stations in a
bike-share system, survey areas in a census release, stores in a
retail chain), so it specializes to that family while staying an
in-context model for new tables from the same family. This is
the many-table counterpart of single-table fine-tuning above.
Use it with tens of tables at minimum, hundreds if you have
them, when you will predict on new tables from the same family.
With one table, fine-tune; with a handful, stay zero-shot and
spend context first.

```python
from kogumo import KogumoRegressor

model = KogumoRegressor(tier="zepto", num_estimators=8)
# tables: list of DataFrames sharing a schema, each containing
# "target", or a list of (X, y) tuples. validation_tables are
# whole tables held out of training; without them, 20% of tables
# are split off by table (val_table_frac=0.2).
model.diet(tables, target="target",
           validation_tables=validation_tables,
           static_cols=["capacity", "latitude", "longitude"])
hist = model.diet_history_
print(hist["initial_val_pinball"], hist["best_val_pinball"],
      hist["best_step"])
model.use(X_new_table, y_new_table)   # context from a new table
pred = model.predict(X_query)
q = model.predict_quantiles(X_query)
```

Low level, on a `NanoKumoTabular` checkpoint:

```python
from kogumo import NanoKumoTabular, diet_train, save_checkpoint

model = NanoKumoTabular.from_pretrained(
    "Nanite-Labs/nanites-kogumo-zepto-tabular", "model.pt",
    device="cpu")
model, hist = diet_train(
    model, tables, target="target",
    validation_tables=validation_tables,
    static_cols=["capacity", "latitude", "longitude"])
save_checkpoint(model, "kogumo-zepto-diet.pt")
```

Recommended setup, which is the default in both languages:
full fine-tuning at `lr=1e-4`, `steps=450`, `context_size=1024`,
`query_size=256`, `donor_frac=0.5`, `val_table_frac=0.2`,
`eval_every=50`, `seed=0`, `n_seeds=1`, `temporal=False`.
Checkpoint selection uses normalized pinball on whole held-out
tables, evaluated at step 0, every `eval_every` steps, and at
the end, so the returned weights are never worse on validation
than the starting checkpoint. Row-level validation splits leak
table identity and flatter the result; hold out whole tables,
ideally a deployment-like group (a whole city, a whole region),
and keep a final set of tables that neither training nor dose
selection touches.

Mixed donor context is what makes static per-table specs
usable. A spec column (capacity, coordinates, a region code) is
constant inside one table, and a constant column carries no
signal. Each training episode therefore builds its context half
from the target table and half from donor blocks of other
tables (`donor_frac=0.5`), so specs vary inside the context
while the query rows stay on the target table. Declare spec
columns with `static_cols`; the call refuses `donor_frac=0`
with static columns declared, because that combination cannot
learn from them. Set `temporal=True` for time-ordered tables:
episodes take a contiguous context block followed by the query
block. Set `n_seeds=3` if the compute budget allows: several
seeds are trained from the same starting checkpoint and
weight-averaged into one checkpoint (model soup), with
`soup_val_pinball` in the history.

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

Dose is family-dependent, so validate `lr` around 1e-4 on
held-out tables before trusting a diet on a new family, and do
not import the diet dose into single-table fine-tuning, where
the default stays `lr=1e-5` with pinball selection
(`val_metric="pinball"`). Runnable smoke version on a synthetic
family with a random-init zepto and a few steps:
`examples/diet.py`. It proves the plumbing, not the gain; the
gain only shows with a pretrained checkpoint, many real tables,
and the full dose. The R package mirrors this as
`kogumo_diet()` with identical defaults; see
`vignette("diet", package = "kogumo")`.

## Extensions: conformal, ensemble selection, gated boosting

Readable scikit-learn wrappers first. Each one does the honest
bookkeeping itself (a held-out calibration split, or out-of-fold
predictions) and composes with clone, cross_val_score, and
pipelines. `use` and `fit` are the same operation on all three.

```python
from sklearn.linear_model import Ridge
from kogumo import (CaruanaEnsemble, ConformalRegressor,
                    KogumoRegressor, ResidualBoostingRegressor)

# Conformalized quantile intervals. 25% of the rows are held out
# for calibration; the base model only sees the rest as context.
# method="mondrian" gives each predicted-median quintile its own
# correction, for regime-conditional coverage.
conformal = ConformalRegressor(
    estimator=KogumoRegressor(tier="zepto"), alpha=0.2,
    calibration_size=0.25, random_state=0)
conformal.use(X_train, y_train)
pred = conformal.predict(X_test)               # median
lower, upper = conformal.predict_interval(X_test)   # 80% interval
q = conformal.predict_quantiles(X_test)  # interval columns calibrated
print(conformal.correction_, conformal.raw_cal_coverage_)

# Caruana greedy ensemble selection with replacement, on honest
# out-of-fold predictions. Candidates are any sklearn regressors:
# kogumo tiers or context variants, pipelines, trees.
ensemble = CaruanaEnsemble([
    ("kogumo", KogumoRegressor(tier="zepto")),
    ("kogumo_ctx64", KogumoRegressor(tier="zepto", context_size=64)),
    ("ridge", Ridge()),
], cv=5)
ensemble.use(X_train, y_train)
print(ensemble.weights_, ensemble.picks_, ensemble.oof_rmse_)
pred = ensemble.predict(X_test)

# Gated residual boosting. The default residual estimator is a
# clone of the base (kogumo boosting kogumo); the out-of-fold
# residual correlation decides whether boosting happens at all.
# residual_estimator="hgb" swaps in the vendored histogram
# gradient boosting tree corrector (own C++ core, no XGBoost or
# LightGBM dependency), which captured about six times the
# pinball gain of self-boosting on the census income many-table
# testbed. Opt-in: it makes the model kogumo plus trees.
boosted = ResidualBoostingRegressor(cv=5)
# boosted = ResidualBoostingRegressor(cv=5, residual_estimator="hgb")
boosted.use(X_train, y_train)
print(boosted.gate_.boost, boosted.resid_corr_, boosted.shrinkage_)
pred = boosted.predict(X_test)   # base alone when the gate refuses
```

The one rule that makes all of them honest: calibration and
selection inputs must be held out. The wrappers guarantee that by
construction. For temporal data pass a blocked cv splitter (for
example `TimeSeriesSplit`) to `CaruanaEnsemble` and
`ResidualBoostingRegressor`; shuffled or stratified folds leak
regime neighbors on time series. `ConformalRegressor` splits at
random, so on non-stationary temporal data prefer the low-level
core on blocked out-of-fold quantiles. Conformal calibration fixes
aggregate coverage; it does not guarantee coverage in the tails or
in any particular regime, which is what `method="mondrian"` is for.

Boosting a tiny TFM with itself works on iid tables (measured OOF
residual correlation +0.10 to +0.34) and fails on temporal regime
data (correlation -0.34 in a temporal regime test). That is what the gate
is for: positive residual correlation means boost, negative means
refuse, and shrinkage picks how much. One gated round is the whole
effect; second-round residual predictions anti-correlate on the
testbeds measured, for self-boosting and the tree corrector alike.
The tree corrector is squared-loss and numeric-only, a residual
corrector rather than a general boosting replacement, and the
package now ships a compiled extension (platform wheels; source
builds need a C++17 compiler). See `examples/extensions.py`
for a runnable version of everything above.

### Low-level functional core

The wrappers are built on native-numpy functions that operate on
out-of-fold predictions and quantile matrices you compute yourself.
They mirror the R package functions of the same names. Use them
when you already have honest OOF inputs, for example from blocked
folds on temporal data. In-context or in-sample inputs leak, and
selection or calibration on leaked inputs will mislead.

```python
from kogumo import (boost_gate, boost_shrinkage, caruana,
                    conformal_cqr, conformal_mondrian)

# Caruana greedy ensemble selection with replacement.
# oof: [n, n_candidates] OOF predictions, one column per candidate
# (for example tier x context-length combinations).
sel = caruana(oof, y, max_picks=30)
weights = sel.weights             # dict, sums to 1; also .counts, .picks,
                                  # .oof_rmse, .single_rmse

# Gated residual boosting: fit a second pass on the base residuals
# (also OOF), then let the residual correlation decide.
gate = boost_gate(base_oof, resid_oof, y)
if gate.boost:                    # gate.resid_corr > 0 by default
    shrink = boost_shrinkage(base_oof, resid_oof, y)
    lr = shrink.lr                # 0 when no shrinkage beats the base
    # final = base_pred + lr * resid_pred

# Conformalized quantile regression: widen the raw p10/p90 interval
# by one correction estimated on a calibration split.
# lower/upper are 0-based column indices into the 99 quantiles.
cal = conformal_cqr(q_cal, y_cal, q_test, alpha=0.2)
lo, hi = cal.lower, cal.upper              # 80% interval, test rows
print(cal.correction, cal.raw_cal_coverage)

# Mondrian CQR: a separate correction per group (default quintiles
# of the grouping variable, typically the predicted median), for
# when aggregate coverage looks fine but one regime undercovers.
cal_g = conformal_mondrian(q_cal, y_cal, q_test,
                           group_cal=median_cal, group_test=median_test,
                           alpha=0.2, n_groups=5)
lo, hi = cal_g.lower, cal_g.upper          # also .corrections, .edges
```

## Classification: 2 to 10 labels, nano and atto published

`KogumoClassifier` is the classification counterpart of
`KogumoRegressor`: same in-context contract, 10-class head, binary as
K = 2. Nano and atto classification weights are published and
download by default (`tier="atto"` for the smaller checkpoint);
`checkpoint=` or `backend=` override the download.
`StubClassifierBackend()` is
a deterministic centroid stand-in for wiring, examples, and tests; its
numbers are not kogumo performance.

Classification checkpoint repos are separate from regression. Nano
and atto are live at
`Nanite-Labs/nanites-kogumo-nano-tabular-classification` and
`Nanite-Labs/nanites-kogumo-atto-tabular-classification` (pinned
revisions, `model.safetensors`, 10-class head).

Nano benchmark evidence is pilot only: 3 TabArena classification
datasets, 30 splits each, on the model card. Atto benchmark evidence is also pilot only: 3 TabArena
classification datasets, 30 splits each, context 4096, 4 estimators
(anneal log loss 0.0283, MIC 0.4543, blood-transfusion AUC about
0.746, 89/90 paired splits vs RF defaults, model card). The full
38-dataset TabArena classification run is pending for both tiers;
do not present either pilot as a full benchmark result.

```python
from kogumo import (CalibratedClassifier, CaruanaClassifier,
                    ConformalClassifier, KogumoClassifier,
                    LogOddsBoostingClassifier, StubClassifierBackend,
                    classification_metrics)

base = KogumoClassifier()  # nano download on first use
calibrated = CalibratedClassifier(base).fit(X_train, y_train)
proba = calibrated.predict_proba(X_test)      # [n, K], K <= 10
labels = calibrated.predict(X_test)
top_labels, top_proba = calibrated.predict_topk(X_test, k=3)
metrics = classification_metrics(y_test, proba)
print(calibrated.oof_metrics_)                # raw vs calibrated OOF
```

Calibration methods are temperature, vector, and Dirichlet scaling for
multiclass, Platt and isotonic one-vs-rest for binary, with
`method="auto"` selected by cross-fitted log loss. Report log loss,
Brier, ECE/reliability, and per-class results; OvR AUC is ranking only.
Calibrate before threshold tuning, decision curves, or expected-cost
decisions. Binary decisions use `threshold=`; multiclass decisions use
argmax or a K x K `cost_matrix` with argmin expected cost. Imbalance
tools are `class_weight=`, `balanced_context=`, `class_weights()`,
`prior_correction()`, and `balanced_context_indices()`.

`LogOddsBoostingClassifier` is gated by cross-fitted OOF log loss.
Binary uses one logistic hgb.cpp booster with base log-odds as offset;
multiclass uses one logistic booster per class, one-vs-rest,
renormalized by softmax, not a joint softmax booster.
`residual_estimator="self"` swaps trees for kogumo context refits.
`CaruanaClassifier` selects ensemble weights by OOF log loss or OvR
AUC. `ConformalClassifier` returns APS/RAPS prediction sets with
marginal coverage and mean set size reported together.

Training adapters are `finetune_classifier()` (cross-entropy, optional
teacher-probability distillation with temperature, held-out log-loss
selection) and `diet_classifier()` (many related tables, mixed donor
context, held-table log-loss selection, optional soup).
Explainability is `permutation_importance_classifier()`,
`partial_dependence_classifier()`, and
`plot_classification_calibration()` with the viz extra. Runnable
wiring example: `examples/classification.py`.

## Explainability

Context models need their own interpretability: generic SHAP answers
the wrong question half the time when predictions come from labeled
context rows. The native tools return tidy DataFrames:

```python
from kogumo import (ale, calibration_report, context_influence,
                    explain_prediction, nearest_context,
                    partial_dependence, permutation_importance,
                    shap_predict_fn)

# Query scope permutes query columns (what the prediction relies on).
# Context scope permutes the stored context and refits (what the
# learned relationship relies on). Different questions, both useful.
importance = permutation_importance(model, X_test, y_test, scope="both")

pdp = partial_dependence(model, X_test, "age")   # median, mean, interval width
effects = ale(model, X_test, "age")              # accumulated local effects
influence = context_influence(model, X_test)     # leave-block-out context shifts
near = nearest_context(model, X_test, k=5)       # closest context rows
local = explain_prediction(model, X_test.iloc[[0]])  # occlusion contributions
report = calibration_report(y_test, model.predict_quantiles(X_test))
print(report)  # coverage overall and by predicted-median decile, PIT, pinball
```

Caveats, stated plainly: correlated features split permutation
importance between them. Occlusion contributions are not Shapley
values and need not sum to the prediction. Context influence shows
which context rows move a prediction, it is not causal. Recipe sign
flips are handled inside the model, so these tools report effects in
original feature space.

Adapters: `shap_predict_fn(model)` returns a plain median-prediction
callable for `shap.KernelExplainer` and friends, with no shap
dependency here. scikit-learn inspection tools also work through the
estimator today: `sklearn.inspection.permutation_importance` and
`sklearn.inspection.partial_dependence` both run on a fitted
`KogumoRegressor`. Plots: `plot_importance()`, `plot_pdp()`, `plot_ale()`,
`plot_calibration()`, `plot_explanation()`, and
`plot_context_influence()` turn the result frames into plotnine
figures (optional `viz` extra, `pip install plotnine`). The
frames stay the source of truth; plots are views of them.
Worked example: `examples/explainability.py`.

## Python and R parity

| feature | Python | R |
|---|---|---|
| use / fit (store context, no training) | `KogumoRegressor.use()` / `.fit()` | `kogumo_use()` / `kogumo_fit()` |
| predict quantiles | `KogumoRegressor.predict_quantiles()` | `predict(..., type = "quantile")` |
| fine-tune | `finetune(model, X, y, freeze=...)` | `kogumo_finetune(object, ...)` |
| distillation | `finetune(..., teacher=..., X_unlabeled=...)` | `kogumo_finetune(..., teacher=..., x_unlabeled=...)` |
| stage-3 diet training | `diet_train(model, tables, ...)` / `KogumoRegressor.diet(tables, ...)` | `kogumo_diet(object, tables, ...)` |
| conformal intervals (readable) | `ConformalRegressor` (`.use()` / `.fit()`, `.predict_interval()`) | `kogumo_conformal()` (`predict(..., type = "interval")`) |
| ensemble selection (readable) | `CaruanaEnsemble` (`.use()` / `.fit()`, `.weights_`) | `kogumo_ensemble()` (`kogumo_weights()`) |
| gated residual boosting (readable) | `ResidualBoostingRegressor` (`.use()` / `.fit()`, `.gate_`) | `kogumo_boost()` |
| conformal core (CQR + Mondrian) | `conformal_cqr()`, `conformal_mondrian()` | `kogumo_conformal_cqr()`, `kogumo_conformal_mondrian()` |
| Caruana core | `caruana()` | `kogumo_caruana()` |
| boosting gate + shrinkage core | `boost_gate()`, `boost_shrinkage()` | `kogumo_boost_gate()`, `kogumo_boost_shrinkage()` |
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

Quantile column arguments are 0-based here (`lower=9, upper=89` for
p10/p90) and 1-based in R (`lower = 10, upper = 90`); classification
class codes are likewise 0-based here and 1-based in R. Defaults
already encode this in both packages.

## KV-cached prediction (repeated queries)

For many query batches against one context, use `fit`/`predict`, the
context keys/values are cached and replayed instead of recomputed:

```python
model.fit(x=context_table, y=context_targets, num_estimators=8)
out = model.predict(query_table)   # fast; repeat as needed
model.clear()                      # drop the cache
```

Verified identical outputs across repeated cached predicts; the TabArena
benchmark numbers in the whitepaper were produced through this path.
**Zepto recommended inference config:** `num_estimators=8` and context cap 8192
rows (pass via your harness; defaults here suit micro/nano/pico/femto).
**Atto recommended inference config:** `num_estimators=8`, context cap 16384
rows, 250 cols/estimator. At that config atto scores geo 0.948 vs RF-default
with 10/13 wins (0.985, 7/13 at the tier-comparable 4-estimator, ctx-4096
protocol). The 16384-row context is extrapolation beyond pretraining lengths
and was separately benchmarked; ctx 32768 also holds 10/13 at geo 0.952.
Context reconciliation: pretraining tops out at 4096 rows and the headline benchmark
protocol caps context at 4096 for every tier including zepto; zepto's 8192 setting
extends beyond pretraining lengths (extrapolation) and was separately benchmarked
(geo 1.000 vs RF-default, 8/13 wins, see whitepaper section 5).

## Tier table (TabArena regression subset, 13 datasets / 222 splits)

Geo-mean RMSE ratio vs RandomForest-default (lower is better; RF = 1.000):

| tier | params | geo vs RF | wins vs RF | fit+infer (222 splits) |
|---|---|---|---|---|
| micro | 3.67M | **0.942** | 10/13 | 46s + 32s |
| nano | 2.22M | **0.943** | 10/13 | 45s + 31s |
| nano-v1.5 | 2.22M | **0.935** (0.929 @8est/ctx4096, 0.907 @8est/ctx16384) | 10/13 (12/13 @ctx16384) | 40s + 29s |
| pico | 0.72M | 0.974 | 8/13 | 32s + 18s |
| femto | 0.40M | 1.017 | 7/13 | 27s + 12s |
| atto (distilled) | 0.35M | 0.985 (0.948 @8est/ctx16384) | 7/13 (10/13 @rec. config) | 85s + 36s @rec. config |
| zepto (distilled) | 0.18M | 1.025 (1.000 @8est/ctx8192) | 6/13 (8/13 @rec. config) | 26s + 11s |

Reference: upstream Kumo-Small (28.5M) scores 0.859 geo / 12 wins at about 6x micro's time.

## Notes / caveats

- Regression tiers predict 99 quantiles in original target units; point
  prediction = mean/median over quantiles. Classification supports 2 to
  10 labels; nano and atto classification weights download by
  default. Nano and atto classification benchmark evidence is
  pilot only (3 datasets, 30 splits each), full TabArena
  classification pending.
- Pretrained on synthetic SCM-prior tables (at most 4096 rows, at most 32 cols at train time);
  inference recipe caps 100 cols/estimator; raise context to 8192 rows for
  zepto, and to 16384 rows with 250 cols/estimator for atto.
- Inference on CPU works (fp32). On CUDA+autocast, SDM's Triton RMSNorm kernel may
  need Python headers; the training/eval harness in the dev repo forces SDM's
  pure-PyTorch fallback, apply the same one-liner if Triton JIT fails:
  `import sdm._kernels.rms_norm_cast as r; r._triton_rms_norm_cast = None`
  (patch every loaded copy if your import setup loads sdm twice).
- License: Apache-2.0 (code + checkpoint weights; independently trained from
  scratch on synthetic data, upstream Kumo weights are not redistributed).
