# Kogumo R translation inventory

Goal: full pure-R kogumo, torch for R, no reticulate, no Python at
runtime. In the style of brulee's TabICL and TabPFN ports: pretrained
weights downloaded once, formula and recipe interfaces, predict types
"numeric" and "quantile", tibble output.

Status: complete. Backbone, recipe, interface, and extensions are
implemented in native R torch and parity-tested against Python
(max absolute quantile difference under 1e-5 for every tier on the
inst/testdata fixture). The inventory below is kept as the record of
what was translated. Remaining external step: publish
model.safetensors to each Nanite-Labs Hugging Face repo (conversion
script in tools/convert_checkpoint.py); until then weights_path
points at a local file. Fine-tuning stays Python-side; the R package
is inference only, matching brulee.

## Source of truth

- Python package: kogumo/model.py (191 lines), kogumo/config.py
  (85 lines, translated in R/config.R), kogumo/finetune.py (311 lines,
  training-side, stays Python; R package is inference only, matching
  brulee).
- Backbone: NVIDIA structured-data-models (sdm), pinned in
  pyproject.toml. Only the tabular path is needed. Relational,
  timeseries, and TLP subpackages are out of scope.

## Backbone modules to translate

From sdm/models/kumo/tabular/:

| File | Lines | Contents | R target |
|---|---|---|---|
| model.py | 403 | _KumoTabular assembly, KumoTabular ICL wrapper | R/model.R |
| row_embedding.py | 377 | interleaved induced column-attention and row-attention encoder, readout tokens | R/row_embedding.R |
| icl.py | 198 | ICL transformer blocks, length-aware query scaling, context masking | R/icl.R |
| batching.py | 139 | estimator batching, context/query packing | R/batching.R |
| cell_embedding.py | 109 | grouped-Fourier cell embedding, categorical mask, missingness | R/cell_embedding.R |
| block.py | 102 | shared transformer block pieces | R/block.R |
| recipe.py | 71 | default inference recipe assembly | R/recipe.R |

Shared pieces outside the tabular folder that the tabular path uses:

- sdm/models/base/icl.py: ICLModel fit/predict machinery, estimator
  loop, cache handling. Translate the inference subset only.
- sdm/_attention/: attention backends. R torch scaled_dot_product_
  attention covers the plain path; flash-attention, fp8, and triton
  kernels are performance extras and are not translated. Watch for
  query-scaling semantics: checkpoint keys were renamed
  .sdpa.query_scaling. to .query_scaling. in the Python loader.
- sdm/ensemble.py and sdm/processing/ensemble.py: estimator averaging
  with trimming.

## Recipe processors to translate

Kogumo shrinks the upstream recipe (kogumo/model.py default_recipe):
max 100 columns per estimator (upstream 500), RankGaussian max_knots
1024 (upstream 8192). Processors on the inference path, from
sdm/processing/:

- numerical/rank_gaussian.py (177): rank-Gaussian transform with
  knots. Highest-risk processor for numeric parity.
- common/select.py (133): SelectColumns, column subsampling per
  estimator. Randomness must be seedable and documented; exact RNG
  parity with Python is not required, distribution parity is.
- numerical/standardize.py (98) and numerical/flip_sign.py (81):
  target transform, applied per estimator, inverted on output.
- common/ensemble.py (187) and processing/ensemble.py (215):
  AverageEstimators with trim_fraction 0.2.
- output/sort.py (39): SortQuantiles, enforce monotone quantiles.
- numerical/impute.py (102), categorical handling: kogumo currently
  supports numerical features only (supported_feature_stypes), which
  keeps the first translation pass small. Categorical support is a
  later decision, not a silent omission.
- common/shuffle.py (194), common/choice.py (183): estimator-level
  permutations of columns and sign flips.

Everything else under sdm/processing (text, datetime, tfidf, pca,
power transforms, and so on) is off the kogumo inference path and is
not translated.

## Checkpoint conversion to safetensors

Current HF repos ship model.pt (PyTorch pickle). R loads safetensors
only; no pickle, no Python.

Plan:

1. One-time Python conversion script (build-side only, not shipped in
   the R package): load each tier checkpoint, extract the state dict,
   write model.safetensors with identical tensor names and fp32
   dtypes. Record the config payload as safetensors metadata.
2. Publish model.safetensors alongside model.pt in each
   Nanite-Labs/nanites-kogumo-<tier>-tabular repo. Sizes are small:
   zepto about 0.77 MB, micro about 14.8 MB, whole ladder under
   30 MB.
3. R side: kogumo_download_weights() fetches and caches under
   tools::R_user_dir("kogumo", "cache"); safetensors::safe_load_file
   reads tensors; load into the nn_module tree by exact name. Any
   name mismatch is a hard error, never a silent partial load.
4. Version pinning: R torch and libtorch versions do not affect
   safetensors contents, which is the point. Record the conversion
   script version in the safetensors metadata.

## Parity-test plan against Python fixtures

Fixtures generated once from the Python package, committed as small
CSV or RDS files under r/tests/testthat/fixtures/:

1. Config parity: tier configs equal kogumo/config.py values.
   (Done, test-config.R.)
2. Extension parity: Caruana weights, boost gate and shrinkage, CQR
   and Mondrian corrections on fixed OOF matrices match the Python
   experiment scripts to 1e-8. Pure functions, base R, runs anywhere.
3. Processor parity: RankGaussian, Standardize, FlipSign, SortQuantiles,
   AverageEstimators on fixed inputs, tolerance 1e-6.
4. Module parity: cell embedding, one encoder stage, one ICL block on
   fixed random inputs with zepto weights, tolerance 1e-5. Requires
   torch R package; tests skip when torch is unavailable.
5. End-to-end parity: zepto, fixed context (512 rows) and query
   (64 rows), single estimator, no column subsampling, fixed seed.
   Quantile matrix tolerance 1e-4. Then multi-estimator with seeded
   permutations, tolerance loosened and documented.
6. Benchmark parity: SP15 zepto context 8192, test RMSE within seed
   noise of the Python 8.708 (8 estimators). This is the acceptance
   test for calling the translation done.

## Interface plan

- kogumo_fit(x, y, tier), formula and recipe methods via hardhat,
  in brulee style.
- predict(object, new_data, type = c("numeric", "quantile")).
  Numeric is the median (or mean) over quantiles, documented.
  Quantile returns a tibble of q001..q099 or a quantile matrix.
- Extensions as separate verbs on OOF predictions:
  kogumo_caruana(), kogumo_boost_gate() plus shrinkage,
  kogumo_conformal_cqr(), kogumo_conformal_mondrian(). Split strategy
  (stratified vs blocked) is an explicit argument wherever folds are
  constructed. No stratified default for temporal data.
- parsnip registration is a later, separate decision.

## Known risks

- RankGaussian knot interpolation parity.
- Attention query scaling and length-aware scaling semantics.
- Estimator RNG: column permutations and sign flips differ from
  Python; single-estimator parity first, ensemble parity statistical.
- R torch API drift: verified against torch 0.17.0 (libtorch 2.8.0
  CPU) on R 4.4.2, 2026-12-24. DESCRIPTION requires torch >= 0.13.0;
  older versions are untested.
- Memory: context 16384 with atto on CPU is the heavy case; batching
  translation must respect the same caps as Python.
