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
