# SPDX-License-Identifier: Apache-2.0
# Histogram gradient boosting, vendored C++ core (hgb.cpp). This is
# the tree residual learner behind kogumo_boost(residual = "hgb").
# Clean-room squared-error histogram booster (255 value bins plus a
# missing bin, leaf-wise growth, L2 leaf regularization, shrinkage),
# implemented once in src/hgb.hpp and vendored into both packages so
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
# Limits: squared loss only, numeric features only, no categorical
# splits or monotonic constraints. A residual corrector, not a
# general gradient boosting replacement. NA and infinite feature
# values go to a learned missing direction at each split; targets
# must be finite.

.kogumo_hgb_params <- function(max_iter, learning_rate,
                               max_leaf_nodes, min_samples_leaf,
                               l2_regularization, max_bins,
                               early_stopping, validation_fraction,
                               n_iter_no_change, seed) {
  c(max_iter, learning_rate, max_leaf_nodes, min_samples_leaf,
    l2_regularization, max_bins, as.numeric(early_stopping),
    validation_fraction, n_iter_no_change, seed)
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
#' the pinball gain of self-boosting. Squared loss only, numeric
#' features only; NA and infinite values take a learned missing
#' direction at each split.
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
#' @return Object of class `kogumo_hgb` with the fitted `state`
#'   (plain lists, saveRDS-safe), `n_trees`, and `feature_names`.
#' @export
kogumo_hgb <- function(x, y, max_iter = 200, learning_rate = 0.06,
                       max_leaf_nodes = 31, min_samples_leaf = 20,
                       l2_regularization = 0, max_bins = 255,
                       early_stopping = FALSE,
                       validation_fraction = 0.1,
                       n_iter_no_change = 10, seed = 7) {
  x <- .kogumo_hgb_matrix(x)
  y <- as.numeric(y)
  if (nrow(x) != length(y)) stop("x and y length mismatch")
  if (nrow(x) == 0 || ncol(x) == 0) {
    stop("x must have at least one row and one column")
  }
  if (any(!is.finite(y))) {
    stop("y must be finite for hgb residual boosting")
  }
  params <- .kogumo_hgb_params(
    max_iter, learning_rate, max_leaf_nodes, min_samples_leaf,
    l2_regularization, max_bins, early_stopping,
    validation_fraction, n_iter_no_change, seed)
  state <- .Call("kogumo_hgb_fit", x, y, params, PACKAGE = "kogumo")
  structure(
    list(state = state, params = params,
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
