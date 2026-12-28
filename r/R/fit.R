# SPDX-License-Identifier: Apache-2.0
# User interface: kogumo_fit / predict, S3, formula and data frame.
# In-context regression: fit stores context and recipe, predict runs
# the backbone per estimator and combines quantile outputs.

#' Fit a kogumo model on context data
#'
#' No parameters are trained. The checkpoint is pretrained; fitting
#' stores context rows and the inference recipe for in-context
#' learning at predict time. `kogumo_use()` is an exact alias of
#' `kogumo_fit()` with the more honest verb for a pretrained model,
#' matching `KogumoRegressor.use()` in the Python package. `fit`
#' remains for convention.
#'
#' @param x Data frame or matrix of numeric features, or a formula.
#' @param y Numeric response vector (not needed with formula).
#' @param data Data frame for the formula interface.
#' @param tier One of `kogumo_tiers()`.
#' @param num_estimators Number of ensemble estimators. Each uses a
#'   different preprocessing option, sign flips, and column order.
#' @param context_size Maximum labeled rows kept as context. `NULL`
#'   uses the per-tier cap mirroring Python (zepto 8192, atto 16384,
#'   others 4096); when data exceeds the cap the most recent rows
#'   are kept.
#' @param weights_path Optional local safetensors file. Default
#'   downloads and caches from Hugging Face.
#' @param seed Optional RNG seed for estimator randomization. Stored
#'   on the fit so OOF refits reuse it.
#' @param ... Passed to methods.
#' @param formula Model formula, for the formula interface.
#' @return Object of class `kogumo_fit`.
#' @export
kogumo_fit <- function(x, ...) UseMethod("kogumo_fit")

#' @rdname kogumo_fit
#' @export
kogumo_use <- kogumo_fit

#' @rdname kogumo_fit
#' @export
kogumo_fit.default <- function(x, y, tier = "zepto",
                               num_estimators = 8L,
                               context_size = NULL,
                               weights_path = NULL, seed = NULL,
                               ...) {
  x <- as.matrix(x)
  if (!is.numeric(x)) stop("features must be numeric")
  y <- as.numeric(y)
  if (nrow(x) != length(y)) stop("x and y length mismatch")
  tier <- match.arg(tier, kogumo_tiers())
  context_cap <- .kogumo_context_cap(tier, context_size)
  if (nrow(x) > context_cap) {
    keep <- seq.int(nrow(x) - context_cap + 1L, nrow(x))
    x <- x[keep, , drop = FALSE]
    y <- y[keep]
  }
  if (!is.null(seed)) set.seed(seed)
  recipe <- .kogumo_recipe_fit(x, y, num_estimators)
  model <- kogumo_model(tier)
  state <- .kogumo_load_weights(tier, weights_path)
  .kogumo_load_state(model, state)
  structure(
    list(tier = tier, model = model, recipe = recipe,
         x_context = x, y_context = y,
         feature_names = colnames(x),
         num_estimators = num_estimators,
         context_size = context_size,
         context_cap = context_cap,
         seed = seed,
         weights_path = weights_path),
    class = "kogumo_fit"
  )
}

#' @rdname kogumo_fit
#' @export
kogumo_fit.formula <- function(formula, data, tier = "zepto",
                               num_estimators = 8L,
                               context_size = NULL,
                               weights_path = NULL, seed = NULL,
                               ...) {
  frame <- stats::model.frame(formula, data = data,
                              na.action = stats::na.pass)
  y <- stats::model.response(frame)
  x <- stats::model.matrix(formula, data = frame)
  intercept <- match("(Intercept)", colnames(x))
  if (!is.na(intercept)) x <- x[, -intercept, drop = FALSE]
  fit <- kogumo_fit.default(x, y, tier = tier,
                            num_estimators = num_estimators,
                            context_size = context_size,
                            weights_path = weights_path, seed = seed)
  fit$terms <- stats::terms(formula, data = data)
  fit
}

#' Predict with a fitted kogumo model
#'
#' @param object A `kogumo_fit` object.
#' @param new_data Data frame or matrix of query features.
#' @param type `"numeric"` for the mean over quantiles, `"quantile"`
#'   for the full 99-quantile matrix, `"median"` for q050.
#' @param ... Unused.
#' @return Numeric vector, or matrix with columns q001..q099.
#' @export
predict.kogumo_fit <- function(object, new_data,
                               type = c("numeric", "quantile",
                                        "median"),
                               ...) {
  type <- match.arg(type)
  if (!is.null(object$terms) && is.data.frame(new_data)) {
    frame <- stats::model.frame(stats::delete.response(object$terms),
                                data = new_data,
                                na.action = stats::na.pass)
    x_query <- stats::model.matrix(stats::delete.response(object$terms),
                                   data = frame)
    intercept <- match("(Intercept)", colnames(x_query))
    if (!is.na(intercept)) {
      x_query <- x_query[, -intercept, drop = FALSE]
    }
  } else {
    x_query <- as.matrix(new_data)
  }
  if (!is.null(object$feature_names) &&
      !is.null(colnames(x_query))) {
    x_query <- x_query[, object$feature_names, drop = FALSE]
  }
  recipe <- object$recipe
  predictions <- vector("list", object$num_estimators)
  torch::with_no_grad({
    for (e in seq_len(object$num_estimators)) {
      x_ctx <- .kogumo_recipe_transform(recipe, object$x_context, e)
      x_q <- .kogumo_recipe_transform(recipe, x_query, e)
      y_ctx <- .kogumo_target_transform(recipe, object$y_context, e)
      y_tensor <- torch::torch_tensor(y_ctx,
                                      dtype = torch::torch_float())$unsqueeze(1L)
      pieces <- list()
      for (start in seq(1L, nrow(x_q), by = 512L)) {
        end <- min(start + 511L, nrow(x_q))
        x_all <- rbind(x_ctx, x_q[start:end, , drop = FALSE])
        x_tensor <- torch::torch_tensor(
          x_all, dtype = torch::torch_float())$unsqueeze(1L)
        out <- object$model(x_tensor, y_tensor)
        pieces[[length(pieces) + 1L]] <- as.matrix(out[1L, , ]$cpu())
      }
      predictions[[e]] <- do.call(rbind, pieces)
      gc(verbose = FALSE)
    }
  })
  quantiles <- .kogumo_combine_estimators(recipe, predictions)
  colnames(quantiles) <- sprintf("q%03d", 1:99)
  switch(type,
         numeric = rowMeans(quantiles),
         median = quantiles[, 50L],
         quantile = quantiles)
}

#' @export
print.kogumo_fit <- function(x, ...) {
  cat(sprintf(
    "kogumo %s: %d context rows, %d features, %d estimators\n",
    x$tier, nrow(x$x_context), ncol(x$x_context),
    x$num_estimators))
  invisible(x)
}
