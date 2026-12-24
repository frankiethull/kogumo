# kogumo (R)

A suite of little Kumo tabular foundation models, in pure R.

Six regression tiers, micro (3.67M) to zepto (0.18M), predicting 99
quantiles in one in-context pass. This package is a full translation to
the [torch](https://torch.mlverse.org/) package for R, in the style of
brulee's TabICL and TabPFN ports. **No Python. No reticulate.** Not at
runtime, not as a fallback.

## Status

Scaffold pass. Working today, in native R with tests:

- Tier configurations (`kogumo_config()`, `kogumo_tiers()`)
- Caruana greedy ensemble selection over tier x context candidates
  (`kogumo_caruana()`)
- Gated residual boosting: out-of-fold residual correlation gate and
  shrinkage selection (`kogumo_boost_gate()`, `kogumo_boost_shrinkage()`)
- CQR and Mondrian conformal calibration on quantile matrices
  (`kogumo_conformal_cqr()`, `kogumo_conformal_mondrian()`)
- Safetensors weight download and cache helpers for the Nanite-Labs
  Hugging Face repos

In progress: the torch nn_module translation of the sdm backbone
(cell embedding, interleaved row/column encoder, ICL transformer,
quantile head) and the recipe preprocessing. See TRANSLATION.md for
the full inventory, parity-test plan, and checkpoint conversion plan.
The model skeleton in R/model.R is labeled with TODO markers where
translation is incomplete. It does not run end to end yet, and it was
written against documented torch-for-R APIs on a machine without the
torch R package installed, so it is untested against torch.


## Install

From GitHub (the R package lives in the `r/` subfolder of the metarepo):

```r
# install.packages("remotes")
remotes::install_github("frankiethull/kogumo", subdir = "r")
```

Or from a local clone:

```r
remotes::install_local("kogumo/r")
```

Requires the torch and safetensors R packages. Weights download once
from Hugging Face (Nanite-Labs) as safetensors and cache locally; see
`kogumo_download_weights()` and `kogumo_weights_available()`.

## Examples

Extensions work today on out-of-fold predictions and quantile matrices
from any kogumo tier (or any other model):

```r
library(kogumo)

kogumo_tiers()
kogumo_config("zepto")

# Caruana greedy ensemble selection over candidate OOF predictions:
# oof is a matrix, one column per candidate (tier x context length)
# sel <- kogumo_caruana(oof, y)
# sel$weights

# Gated residual boosting: refuse when residuals anti-correlate
# gate <- kogumo_boost_gate(base_oof, resid_oof, y)
# if (gate$boost) kogumo_boost_shrinkage(base_oof, resid_oof, y)

# CQR conformal calibration, 80% interval from p10/p90 columns:
# fit <- kogumo_conformal_cqr(q_cal, y_cal, q_test, alpha = 0.2)
# mond <- kogumo_conformal_mondrian(q_cal, y_cal, q_test,
#                                   group_cal = med_cal,
#                                   group_test = med_test)
```

Planned core interface, tidymodels style, once the torch translation
lands (not runnable yet):

```r
# fit <- kogumo_fit(y ~ ., data = train, tier = "zepto")
# predict(fit, new_data = test, type = "numeric")
# predict(fit, new_data = test, type = "quantile")
```

## Design

- Weights as safetensors, downloaded once, cached. Zepto is under
  1 MB; the whole ladder is under 30 MB.
- tidymodels-style interface planned: formula and recipe methods,
  predict types "numeric" and "quantile", tibble output.
- Extensions are native R arithmetic on out-of-fold predictions.
  They never needed Python; only the core model did, and that is
  what the translation removes.
- Split strategy is a first-class argument wherever selection or
  calibration uses folds: stratified for iid tables, blocked for
  temporal data. Stratified folds leak regime neighbors on time
  series and will mislead selection.

## License

Apache-2.0, code and weights. Architecture adapted from NVIDIA
structured-data-models (Apache-2.0); see inst/COPYRIGHTS and the
repository NOTICE at the metarepo root.
