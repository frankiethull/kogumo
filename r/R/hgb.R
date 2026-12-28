# SPDX-License-Identifier: Apache-2.0
# Histogram gradient boosting, vendored C++ core (hgb.cpp). This is
# the tree residual learner behind kogumo_boost(residual = "hgb").
# Clean-room squared-error histogram booster (255 value bins plus a
# missing bin, leaf-wise growth, L2 leaf regularization, shrinkage),
# implemented once in src/hgb.h and vendored into both packages so
# results are identical across languages. No XGBoost, LightGBM, or
# CatBoost dependency, and no Rcpp: the binding is .Call over plain
# lists, so fitted objects survive saveRDS.
#
# Why it exists: on the census income many-table testbed, a gated
# tree residual corrector captured about six times the pinball gain
# of kogumo boosting itself (held-state pinball 0.17350 to 0.1707
# with trees vs 0.17306 self-boost). It is opt-in: the default
# residual learner stays kogumo itself, and the out-of-fold gate
# decides whether any correction is applied at all.
#
# kogumo_hgb_classifier() is the binary logistic sibling (gradient
# p - y, hessian p(1-p)); multiclass boosting is one logistic
# booster per class, one-vs-rest, in classification.R. Numeric
# features only, no categorical
# splits or monotonic constraints. A residual corrector, not a
# general gradient boosting replacement. NA and infinite feature
# values go to a learned missing direction at each split; targets
# must be finite.

.kogumo_hgb_params <- function(max_iter, learning_rate,
                               max_leaf_nodes, min_samples_leaf,
                               l2_regularization, max_bins,
                               early_stopping, validation_fraction,
                               n_iter_no_change, seed, loss = 0) {
  c(max_iter, learning_rate, max_leaf_nodes, min_samples_leaf,
    l2_regularization, max_bins, as.numeric(early_stopping),
    validation_fraction, n_iter_no_change, seed, loss)
}

.kogumo_hgb_matrix <- function(x, feature_names = NULL) {
  x <- as.matrix(x)
  if (!is.numeric(x)) stop("features must be numeric")
  storage.mode(x) <- "double"
  if (!is.null(feature_names) && !is.null(colnames(x))) {
    missing <- setdiff(feature_names, colnames(x))
    if (length(missing)) {
      stop("data is missing feature columns: ",
           paste(missing, collapse = ", "))
    }
    x <- x[, feature_names, drop = FALSE]
  }
  x
}

#' Histogram gradient boosting (vendored hgb.cpp)
#'
#' Squared-error histogram gradient boosting from the vendored C++
#' core shared with the Python package, so predictions are identical
#' across languages on identical inputs. Defaults mirror Python
#' `HGBRegressor` exactly. Mainly used through
#' `kogumo_boost(residual = "hgb")`, where it acts as an external
#' tree residual corrector behind the out-of-fold gate; on the
#' census income many-table testbed that captured about six times
#' the pinball gain of self-boosting. Numeric features only; NA and
#' infinite values take a learned missing direction at each split.
#' `sample_weight` multiplies gradient and hessian; `init_offset`
#' is a per-row starting score (base log-odds for logistic residual
#' boosting), in which case predictions are the correction alone.
#'
#' @param x Numeric matrix or data frame of features.
#' @param y Numeric response vector, finite.
#' @param max_iter Boosting iterations (trees).
#' @param learning_rate Shrinkage per tree.
#' @param max_leaf_nodes Leaf-wise growth cap per tree.
#' @param min_samples_leaf Minimum rows per leaf.
#' @param l2_regularization L2 penalty on leaf values.
#' @param max_bins Value bins per feature (plus a missing bin).
#' @param early_stopping Hold out `validation_fraction` for early
#'   stopping with `n_iter_no_change` patience.
#' @param validation_fraction Early-stopping holdout share.
#' @param n_iter_no_change Early-stopping patience.
#' @param seed Seed for the early-stopping split. Mirrors Python
#'   `random_state`.
#' @param sample_weight Optional nonnegative row weights.
#' @param init_offset Optional per-row starting score.
#' @param loss `"squared"` or `"logistic"`.
#' @return Object of class `kogumo_hgb` with the fitted `state`
#'   (plain lists, saveRDS-safe), `n_trees`, and `feature_names`.
#' @export
kogumo_hgb <- function(x, y, max_iter = 200, learning_rate = 0.06,
                       max_leaf_nodes = 31, min_samples_leaf = 20,
                       l2_regularization = 0, max_bins = 255,
                       early_stopping = FALSE,
                       validation_fraction = 0.1,
                       n_iter_no_change = 10, seed = 7,
                       sample_weight = NULL, init_offset = NULL,
                       loss = c("squared", "logistic")) {
  loss <- match.arg(loss)
  x <- .kogumo_hgb_matrix(x)
  y <- as.numeric(y)
  if (nrow(x) != length(y)) stop("x and y length mismatch")
  if (nrow(x) == 0 || ncol(x) == 0) {
    stop("x must have at least one row and one column")
  }
  if (any(!is.finite(y))) {
    stop("y must be finite for hgb residual boosting")
  }
  if (!is.null(sample_weight)) {
    sample_weight <- as.numeric(sample_weight)
    if (length(sample_weight) != nrow(x) ||
        any(!is.finite(sample_weight)) || any(sample_weight < 0)) {
      stop("sample_weight must be finite, nonnegative, length nrow(x)")
    }
  }
  if (!is.null(init_offset)) {
    init_offset <- as.numeric(init_offset)
    if (length(init_offset) != nrow(x) ||
        any(!is.finite(init_offset))) {
      stop("init_offset must be finite, length nrow(x)")
    }
  }
  params <- .kogumo_hgb_params(
    max_iter, learning_rate, max_leaf_nodes, min_samples_leaf,
    l2_regularization, max_bins, early_stopping,
    validation_fraction, n_iter_no_change, seed,
    loss = if (loss == "logistic") 1 else 0)
  state <- .Call("kogumo_hgb_fit", x, y, params, sample_weight,
                 init_offset, PACKAGE = "kogumo")
  structure(
    list(state = state, params = params, loss = loss,
         n_trees = length(state$trees),
         n_features = ncol(x), feature_names = colnames(x)),
    class = "kogumo_hgb"
  )
}

#' @rdname kogumo_hgb
#' @param object A `kogumo_hgb` object.
#' @param new_data Numeric matrix or data frame of query features.
#' @param ... Unused.
#' @export
predict.kogumo_hgb <- function(object, new_data, ...) {
  if (missing(new_data)) stop("new_data is required")
  x <- .kogumo_hgb_matrix(new_data, object$feature_names)
  if (ncol(x) != object$n_features) {
    stop("new_data has ", ncol(x), " features, fit saw ",
         object$n_features)
  }
  .Call("kogumo_hgb_predict", object$state, x, object$params,
        PACKAGE = "kogumo")
}

#' @rdname kogumo_hgb
#' @param x A `kogumo_hgb` object.
#' @export
print.kogumo_hgb <- function(x, ...) {
  cat(sprintf("kogumo hgb: %d trees, %d features\n",
              x$n_trees, x$n_features))
  invisible(x)
}


#' Binary logistic histogram gradient boosting (vendored hgb.cpp)
#'
#' Same core and defaults as `kogumo_hgb()`, logistic loss
#' (gradient p - y, hessian p(1-p)), intercept at the smoothed
#' weighted log-odds. `predict` returns log-odds scores, or the
#' correction alone when fit with `init_offset` (base log-odds),
#' which is how gated log-odds residual boosting uses it.
#' Multiclass is one booster per class, one-vs-rest; see
#' `kogumo_boost_classifier()`. Mirrors Python `HGBClassifier`.
#'
#' @inheritParams kogumo_hgb
#' @param y Binary response, two distinct values.
#' @return Object of class `kogumo_hgb_classifier` with `classes`.
#' @export
kogumo_hgb_classifier <- function(x, y, max_iter = 200,
                                  learning_rate = 0.06,
                                  max_leaf_nodes = 31,
                                  min_samples_leaf = 20,
                                  l2_regularization = 0,
                                  max_bins = 255,
                                  early_stopping = FALSE,
                                  validation_fraction = 0.1,
                                  n_iter_no_change = 10, seed = 7,
                                  sample_weight = NULL,
                                  init_offset = NULL) {
  classes <- sort(unique(y))
  if (length(classes) != 2L) {
    stop("kogumo_hgb_classifier is binary; got ", length(classes),
         " classes. Multiclass uses one booster per class ",
         "(one-vs-rest).")
  }
  fit <- kogumo_hgb(
    x, as.numeric(y == classes[2L]), max_iter = max_iter,
    learning_rate = learning_rate, max_leaf_nodes = max_leaf_nodes,
    min_samples_leaf = min_samples_leaf,
    l2_regularization = l2_regularization, max_bins = max_bins,
    early_stopping = early_stopping,
    validation_fraction = validation_fraction,
    n_iter_no_change = n_iter_no_change, seed = seed,
    sample_weight = sample_weight, init_offset = init_offset,
    loss = "logistic")
  fit$classes <- classes
  class(fit) <- c("kogumo_hgb_classifier", "kogumo_hgb")
  fit
}

#' @rdname kogumo_hgb_classifier
#' @param object A `kogumo_hgb_classifier` object.
#' @param new_data Numeric matrix or data frame of query features.
#' @param type `"score"` log-odds, `"prob"` probability matrix,
#'   `"class"` predicted label.
#' @param ... Unused.
#' @export
predict.kogumo_hgb_classifier <- function(
    object, new_data, type = c("score", "prob", "class"), ...) {
  type <- match.arg(type)
  score <- predict.kogumo_hgb(object, new_data = new_data)
  switch(type,
         score = score,
         prob = {
           p1 <- stats::plogis(pmin(pmax(score, -35), 35))
           out <- cbind(1 - p1, p1)
           colnames(out) <- as.character(object$classes)
           out
         },
         class = object$classes[as.integer(score > 0) + 1L])
}
