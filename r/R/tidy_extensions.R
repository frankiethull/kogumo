# SPDX-License-Identifier: Apache-2.0
# Readable extension interfaces over the functional cores in
# conformal.R, ensemble.R, and boost.R. Pipe-friendly S3 objects in
# the tidymodels style (.pred, .pred_lower, .pred_upper, .row) with
# no hard dependency on tidymodels, tibble, or generics: frames come
# back as tibbles when the tibble package is available and as plain
# data frames with identical columns otherwise. No tidy() or
# glance() generics are defined here; kogumo_weights() is the one
# accessor. The functional cores stay exported and unchanged, and
# every number below is computed by them, so the readable layer and
# the Python package (ConformalRegressor, CaruanaEnsemble,
# ResidualBoostingRegressor) agree by construction.
#
# Split honesty, same warning as the cores: selection, gating, and
# calibration are only as honest as the folds behind them. Shuffled
# folds suit iid tables. Temporal data needs blocked = TRUE (or a
# calibration set drawn from a period that resembles the period
# being predicted), because shuffled folds put regime neighbors on
# both sides of the split and every downstream number is optimistic.

# Tibble when available, data frame otherwise, same columns either
# way. This is the only place the optional dependency is touched.
.as_tidy_frame <- function(x) {
  if (requireNamespace("tibble", quietly = TRUE)) {
    tibble::as_tibble(x)
  } else {
    as.data.frame(x, stringsAsFactors = FALSE)
  }
}

# Run fun() under a seed, restoring the caller's RNG state after, so
# a seeded call is reproducible without side effects on the session.
.kogumo_with_seed <- function(seed, fun) {
  if (is.null(seed)) return(fun())
  had_seed <- exists(".Random.seed", envir = .GlobalEnv,
                     inherits = FALSE)
  if (had_seed) {
    old_seed <- get(".Random.seed", envir = .GlobalEnv,
                    inherits = FALSE)
  }
  on.exit({
    if (had_seed) {
      assign(".Random.seed", old_seed, envir = .GlobalEnv)
    } else if (exists(".Random.seed", envir = .GlobalEnv,
                      inherits = FALSE)) {
      rm(".Random.seed", envir = .GlobalEnv)
    }
  }, add = TRUE)
  set.seed(seed)
  fun()
}

.kogumo_check_count <- function(value, name, minimum = 1L) {
  if (length(value) != 1L || !is.numeric(value) ||
      !is.finite(value) || value < minimum ||
      value != as.integer(value)) {
    stop(name, " must be a single integer of at least ", minimum)
  }
  as.integer(value)
}

# Fold ids for n rows. Blocked folds are contiguous blocks in row
# order (temporal data); shuffled folds are a seeded permutation cut
# into near-equal folds (iid data). Caller handles seeding.
.kogumo_fold_ids <- function(n, folds, blocked = FALSE) {
  folds <- .kogumo_check_count(folds, "folds", 2L)
  if (folds > n) stop("folds cannot exceed the number of rows")
  ids <- as.integer(floor((seq_len(n) - 1) * folds / n)) + 1L
  if (isTRUE(blocked)) return(ids)
  sample(ids)
}

.kogumo_rmse <- function(pred, y) sqrt(mean((pred - y)^2))

# Design matrix from a data frame under stored formula terms, with
# the intercept dropped, exactly as predict.kogumo_fit() builds it.
.kogumo_terms_matrix <- function(terms, data, response = FALSE) {
  tt <- if (response) terms else stats::delete.response(terms)
  frame <- stats::model.frame(tt, data = data,
                              na.action = stats::na.pass)
  x <- stats::model.matrix(tt, data = frame)
  intercept <- match("(Intercept)", colnames(x))
  if (!is.na(intercept)) x <- x[, -intercept, drop = FALSE]
  list(x = x, frame = frame)
}

# Extract a numeric feature matrix and response vector from the
# shapes the readable interfaces accept: a data frame with the
# response column named by y (a string), a data frame or matrix
# plus a numeric y, or a data frame whose response is found through
# stored formula terms (falling back to a column literally named
# "y"). Returns list(x, y).
.kogumo_extract_xy <- function(data, y = NULL, terms = NULL) {
  if (is.null(data)) stop("data must not be NULL here")
  y_vec <- NULL
  if (is.character(y)) {
    if (length(y) != 1L || !is.data.frame(data) ||
        !y %in% names(data)) {
      stop("y as a string must name a column of data")
    }
    y_vec <- as.numeric(data[[y]])
    data <- data[, setdiff(names(data), y), drop = FALSE]
  } else if (!is.null(y)) {
    y_vec <- as.numeric(y)
  }
  if (is.null(y_vec) && is.data.frame(data)) {
    if (!is.null(terms)) {
      got <- tryCatch(.kogumo_terms_matrix(terms, data,
                                           response = TRUE),
                      error = function(e) NULL)
      if (!is.null(got)) {
        y_vec <- as.numeric(stats::model.response(got$frame))
        x <- got$x
        return(.kogumo_finish_xy(x, y_vec))
      }
    }
    if ("y" %in% names(data)) {
      y_vec <- as.numeric(data[["y"]])
      data <- data[, setdiff(names(data), "y"), drop = FALSE]
    }
  }
  if (is.null(y_vec)) {
    stop("supply y as a numeric vector or the name of the ",
         "response column in data")
  }
  x <- if (!is.null(terms) && is.data.frame(data)) {
    .kogumo_terms_matrix(terms, data)$x
  } else {
    as.matrix(data)
  }
  .kogumo_finish_xy(x, y_vec)
}

.kogumo_finish_xy <- function(x, y) {
  x <- as.matrix(x)
  if (!is.numeric(x)) stop("features must be numeric")
  if (nrow(x) != length(y)) stop("x and y length mismatch")
  if (any(!is.finite(y))) stop("y must be finite")
  list(x = x, y = y)
}

# Align a feature matrix to a fit's stored feature names when both
# sides carry names; a column-count check otherwise.
.kogumo_align_x <- function(x, feature_names) {
  if (!is.null(feature_names) && !is.null(colnames(x))) {
    missing <- setdiff(feature_names, colnames(x))
    if (length(missing)) {
      stop("data is missing feature columns: ",
           paste(missing, collapse = ", "))
    }
    x <- x[, feature_names, drop = FALSE]
  } else if (!is.null(feature_names) &&
             ncol(x) != length(feature_names)) {
    stop("data has ", ncol(x), " feature columns, the fit ",
         "expects ", length(feature_names))
  }
  x
}

# Resolve (x, y) for interfaces that default to a fit's stored
# context: data = NULL means the context rows the fit already has.
.kogumo_resolve_xy <- function(fit, data = NULL, y = NULL) {
  if (is.null(data)) {
    if (!is.null(y)) stop("y was supplied without data")
    return(list(x = fit$x_context, y = fit$y_context))
  }
  xy <- .kogumo_extract_xy(data, y, terms = fit$terms)
  xy$x <- .kogumo_align_x(xy$x, fit$feature_names)
  xy
}

.kogumo_check_fit <- function(object, arg = "object") {
  if (!inherits(object, "kogumo_fit")) {
    stop(arg, " must be a kogumo_fit object from kogumo_use()")
  }
  invisible(object)
}

# Refit like an existing fit on new context rows, preserving tier,
# estimator count (or an explicit override), context cap, seed, and
# the fit's current model weights, so fine-tuned or diet-trained
# candidates refit with their adapted weights instead of silently
# reverting to the published checkpoint. Mirrors Python clone().
.kogumo_refit_like <- function(object, x, y,
                               num_estimators = object$num_estimators) {
  fit <- kogumo_use(x, y, tier = object$tier,
                    num_estimators = num_estimators,
                    context_size = object$context_size,
                    weights_path = object$weights_path,
                    seed = object$seed)
  if (!is.null(object$model) && !is.null(fit$model)) {
    .kogumo_restore_state(fit$model,
                          .kogumo_snapshot_state(object$model))
    fit$model$eval()
  }
  if (!is.null(object$terms)) fit$terms <- object$terms
  fit
}

# Honest out-of-fold quantile predictions: each fold is predicted by
# a fresh kogumo_use() whose context excludes that fold. This is the
# shared engine under kogumo_oof(), kogumo_ensemble(), and
# kogumo_boost(). When `fit` is supplied, fold refits preserve its
# seed, context cap, and current (possibly adapted) weights.
# Returns an n by 99 quantile matrix in row order.
.kogumo_oof_quantiles <- function(x, y, tier, num_estimators,
                                  weights_path, fold_ids,
                                  fit = NULL, context_size = NULL) {
  q <- matrix(NA_real_, nrow = nrow(x), ncol = 99L)
  colnames(q) <- sprintf("q%03d", 1:99)
  for (k in sort(unique(fold_ids))) {
    held <- fold_ids == k
    fold_fit <- if (!is.null(fit)) {
      .kogumo_refit_like(fit, x[!held, , drop = FALSE], y[!held],
                         num_estimators = num_estimators)
    } else {
      kogumo_use(x[!held, , drop = FALSE], y[!held],
                 tier = tier,
                 num_estimators = num_estimators,
                 context_size = context_size,
                 weights_path = weights_path)
    }
    q[held, ] <- predict(fold_fit,
                         new_data = x[held, , drop = FALSE],
                         type = "quantile")
  }
  q
}

# New-data matrix under a fit's terms, for handing raw data frames
# to a companion fit (residual pass, ensemble member) that was built
# on the design matrix and has no terms of its own. NULL when the
# fit has no terms or new_data is not a data frame.
.kogumo_new_data_matrix <- function(fit, new_data) {
  if (is.null(fit$terms) || !is.data.frame(new_data)) return(NULL)
  .kogumo_terms_matrix(fit$terms, new_data)$x
}

#' Out-of-fold predictions from a kogumo tier
#'
#' Refits `kogumo_use()` once per fold with that fold held out of the
#' context, then predicts the held fold. The result is the honest
#' input the extension interfaces select, gate, and calibrate on:
#' in-context predictions leak, because the model has seen the
#' answers. Shuffled folds (the default) suit iid tables; for
#' temporal data use `blocked = TRUE`, which makes each fold a
#' contiguous block of rows so regime neighbors cannot straddle the
#' split.
#'
#' @param x A formula (with `data`), or a data frame or matrix of
#'   numeric features. For the print method, a `kogumo_oof` frame.
#' @param y Numeric response vector when `x` is not a formula, or
#'   the name of the response column in `x`.
#' @param data Data frame for the formula interface.
#' @param tier One of `kogumo_tiers()`.
#' @param folds Number of folds.
#' @param blocked Contiguous folds in row order instead of shuffled.
#' @param num_estimators Estimators per fold refit. Default 8,
#'   matching the `kogumo_use()` default, so OOF predictions come
#'   from the same-size ensemble as prediction. A smaller value is
#'   an explicit speed approximation: residuals and intervals then
#'   describe the reduced ensemble, not the deployed one.
#' @param context_size Context cap per fold refit, mirroring
#'   `kogumo_use()`. `NULL` uses the per-tier cap.
#' @param weights_path Optional local safetensors file, passed to
#'   every fold refit. Default downloads and caches from Hugging
#'   Face.
#' @param seed Optional seed for fold assignment and estimator
#'   randomization. The caller's RNG state is restored afterwards.
#' @return A `kogumo_oof` frame (tibble when the tibble package is
#'   available, data frame otherwise) with one row per observation
#'   in original order: `.row`, `y`, `.pred` (mean over the 99
#'   quantiles), `.pred_median`, `.pred_lower` (q010), `.pred_upper`
#'   (q090), and `fold`.
#' @export
kogumo_oof <- function(x, y = NULL, data = NULL, tier = "zepto",
                       folds = 5, blocked = FALSE,
                       num_estimators = 8, context_size = NULL,
                       weights_path = NULL, seed = NULL) {
  tier <- match.arg(tier, kogumo_tiers())
  num_estimators <- .kogumo_check_count(num_estimators,
                                        "num_estimators")
  xy <- if (inherits(x, "formula")) {
    if (is.null(data)) stop("data is required with a formula")
    got <- .kogumo_terms_matrix(stats::terms(x, data = data), data,
                                response = TRUE)
    .kogumo_finish_xy(
      got$x, as.numeric(stats::model.response(got$frame)))
  } else {
    .kogumo_extract_xy(x, y)
  }
  .kogumo_with_seed(seed, function() {
    fold_ids <- .kogumo_fold_ids(nrow(xy$x), folds, blocked)
    q <- .kogumo_oof_quantiles(xy$x, xy$y, tier, num_estimators,
                               weights_path, fold_ids,
                               context_size = context_size)
    frame <- .as_tidy_frame(data.frame(
      .row = seq_len(nrow(xy$x)),
      y = xy$y,
      .pred = rowMeans(q),
      .pred_median = q[, 50L],
      .pred_lower = q[, 10L],
      .pred_upper = q[, 90L],
      fold = fold_ids,
      check.names = FALSE
    ))
    class(frame) <- c("kogumo_oof", class(frame))
    attr(frame, "num_estimators") <- num_estimators
    attr(frame, "tier") <- tier
    frame
  })
}

#' @param ... Unused.
#' @rdname kogumo_oof
#' @export
print.kogumo_oof <- function(x, ...) {
  cat(sprintf(
    paste0("kogumo out-of-fold predictions: %d rows, %d folds, ",
           "median RMSE %.4g, q010-q090 coverage %.3f\n"),
    nrow(x), length(unique(x$fold)),
    .kogumo_rmse(x$.pred_median, x$y),
    mean(x$y >= x$.pred_lower & x$y <= x$.pred_upper)))
  invisible(x)
}

# Quantile columns for a two-sided interval at miscoverage alpha:
# alpha = 0.2 gives columns 10 and 90 (q010, q090) of 99.
.kogumo_alpha_columns <- function(alpha) {
  if (length(alpha) != 1L || !is.numeric(alpha) ||
      !is.finite(alpha) || alpha <= 0 || alpha >= 1) {
    stop("alpha must be a single number in (0, 1)")
  }
  lower <- min(49L, max(1L, as.integer(round(alpha / 2 * 100))))
  c(lower = lower, upper = 100L - lower)
}

# Per-row conformal correction for a kogumo_conformal object, given
# predicted medians (the Mondrian grouping variable).
.kogumo_corrections_for <- function(object, median_pred) {
  if (object$method == "cqr") {
    return(rep(object$correction, length(median_pred)))
  }
  bin <- cut(median_pred, breaks = object$edges,
             include.lowest = TRUE, labels = FALSE)
  correction <- object$corrections[bin]
  correction[is.na(correction)] <- 0
  correction
}

#' Conformal calibration of a kogumo fit
#'
#' Wraps a `kogumo_fit` with conformalized quantile regression (CQR)
#' so `predict(..., type = "interval")` returns calibrated
#' intervals at level `1 - alpha`. The correction is computed by
#' the functional cores `kogumo_conformal_cqr()` and
#' `kogumo_conformal_mondrian()`; `method = "mondrian"` computes a
#' separate correction per group of predicted median, which is the
#' fix for coverage collapsing in one regime (for example the top
#' price quintile) while aggregate coverage looks fine.
#'
#' Calibration rows must not be context rows of the fit, or the
#' interval is calibrated on leaked predictions. Supply them with
#' `calibration` (a data frame carrying the response column, or a
#' feature frame or matrix plus `y`). When `calibration` is `NULL`,
#' a seeded `calibration_frac` of the fit's stored context is held
#' out instead: the model is refit on the remaining context with
#' the same tier, estimator count, and weights, calibrated on the
#' held-out part, and the returned object predicts with that refit,
#' so its context is smaller than the original fit's. The split is
#' a plain shuffle; for temporal data supply `calibration` from a
#' period that resembles the period being predicted.
#'
#' @param object A `kogumo_fit` object. For the predict and print
#'   methods, a `kogumo_conformal` object.
#' @param calibration Calibration data frame or matrix, or `NULL`
#'   to split the stored context (see Details).
#' @param y Calibration response: numeric vector, or the name of
#'   the response column in `calibration`. Not needed when
#'   `calibration` carries the response column of a formula fit.
#' @param alpha Miscoverage level; 0.2 gives an 80% interval from
#'   the q010 and q090 columns.
#' @param method `"cqr"` for one correction, `"mondrian"` for one
#'   correction per predicted-median group.
#' @param n_groups Mondrian groups, split at calibration quantiles
#'   of the predicted median. Tied medians can reduce the number of
#'   groups actually used; the stored `edges` show the real split.
#' @param calibration_frac Fraction of stored context held out when
#'   `calibration` is `NULL`.
#' @param seed Seed for the context split when `calibration` is
#'   `NULL`. The caller's RNG state is restored afterwards.
#' @return Object of class `kogumo_conformal` with the predicting
#'   `fit`, `alpha`, `method`, `correction` (CQR) or `corrections`
#'   and `edges` (Mondrian), `raw_cal_coverage` of the uncorrected
#'   interval on calibration rows, and `n_calibration`.
#' @export
kogumo_conformal <- function(object, calibration = NULL, y = NULL,
                             alpha = 0.2,
                             method = c("cqr", "mondrian"),
                             n_groups = 5, calibration_frac = 0.2,
                             seed = NULL) {
  .kogumo_check_fit(object)
  method <- match.arg(method)
  cols <- .kogumo_alpha_columns(alpha)
  n_groups <- .kogumo_check_count(n_groups, "n_groups", 2L)

  prepared <- .kogumo_with_seed(seed, function() {
    if (!is.null(calibration)) {
      xy <- .kogumo_extract_xy(calibration, y, terms = object$terms)
      xy$x <- .kogumo_align_x(xy$x, object$feature_names)
      list(fit = object, x_cal = xy$x, y_cal = xy$y,
           source = "supplied")
    } else {
      if (!is.null(y)) stop("y was supplied without calibration")
      if (length(calibration_frac) != 1L ||
          !is.numeric(calibration_frac) ||
          calibration_frac <= 0 || calibration_frac >= 1) {
        stop("calibration_frac must be a single number in (0, 1)")
      }
      n <- nrow(object$x_context)
      n_cal <- as.integer(round(calibration_frac * n))
      if (n_cal < 5L || n - n_cal < 5L) {
        stop("stored context of ", n, " rows is too small to ",
             "split at calibration_frac = ", calibration_frac)
      }
      cal <- sort(sample.int(n, n_cal))
      fit <- .kogumo_refit_like(object,
                                object$x_context[-cal, , drop = FALSE],
                                object$y_context[-cal])
      list(fit = fit,
           x_cal = object$x_context[cal, , drop = FALSE],
           y_cal = object$y_context[cal],
           source = "context split")
    }
  })

  q_cal <- predict(prepared$fit, new_data = prepared$x_cal,
                   type = "quantile")
  y_cal <- prepared$y_cal
  lower <- cols[["lower"]]; upper <- cols[["upper"]]
  raw_coverage <- mean(y_cal >= q_cal[, lower] &
                         y_cal <= q_cal[, upper])
  out <- list(fit = prepared$fit, alpha = alpha, method = method,
              lower_col = lower, upper_col = upper,
              raw_cal_coverage = raw_coverage,
              n_calibration = length(y_cal),
              calibration_source = prepared$source)
  if (method == "cqr") {
    core <- kogumo_conformal_cqr(q_cal, y_cal, q_cal, alpha = alpha,
                                 lower = lower, upper = upper)
    out$correction <- core$correction
  } else {
    median_cal <- q_cal[, 50L]
    # Tied medians can make quantile edges repeat, which cut()
    # rejects; step the group count down until interior edges are
    # unique.
    effective <- 0L
    for (g in rev(seq.int(2L, n_groups))) {
      edges <- as.numeric(stats::quantile(
        median_cal, probs = seq(0, 1, length.out = g + 1L),
        names = FALSE))
      interior <- edges[-c(1L, length(edges))]
      if (!anyDuplicated(interior)) { effective <- g; break }
    }
    if (effective < 2L) {
      stop("calibration medians are too tied for Mondrian groups; ",
           "use method = \"cqr\"")
    }
    if (effective < n_groups) {
      warning("tied calibration medians: using ", effective,
              " Mondrian groups instead of ", n_groups)
    }
    core <- kogumo_conformal_mondrian(
      q_cal, y_cal, q_cal, group_cal = median_cal,
      group_test = median_cal, alpha = alpha, lower = lower,
      upper = upper, n_groups = effective)
    out$corrections <- core$corrections
    out$edges <- core$edges
    out$n_groups <- effective
  }
  structure(out, class = "kogumo_conformal")
}

#' Predict with a conformal kogumo fit
#'
#' `type = "interval"` returns a frame (tibble when available) with
#' `.pred` (the predicted median), `.pred_lower`, and
#' `.pred_upper`, the raw alpha interval widened by the conformal
#' correction (per predicted-median group under Mondrian). Bounds
#' are widened further, never narrowed, when a negative correction
#' would otherwise cross the median, so the interval always
#' contains `.pred`. `type = "numeric"` and `"median"` mirror the
#' base fit. `type = "quantile"` returns the 99-quantile matrix
#' with only the two alpha columns adjusted by the correction;
#' other columns are the base fit's, so monotonicity across those
#' two columns is not guaranteed when the correction is large.
#'
#' @param new_data Data frame or matrix of query features.
#' @param type `"interval"`, `"numeric"`, `"median"`, or
#'   `"quantile"`.
#' @param ... Unused.
#' @return A frame for `"interval"`, a numeric vector for
#'   `"numeric"` and `"median"`, a quantile matrix for
#'   `"quantile"`.
#' @rdname kogumo_conformal
#' @export
predict.kogumo_conformal <- function(object, new_data,
                                     type = c("interval", "numeric",
                                              "median", "quantile"),
                                     ...) {
  type <- match.arg(type)
  if (missing(new_data)) stop("new_data is required")
  if (type %in% c("numeric", "median")) {
    return(predict(object$fit, new_data = new_data, type = type))
  }
  q <- predict(object$fit, new_data = new_data, type = "quantile")
  correction <- .kogumo_corrections_for(object, q[, 50L])
  if (type == "quantile") {
    q[, object$lower_col] <- q[, object$lower_col] - correction
    q[, object$upper_col] <- q[, object$upper_col] + correction
    return(q)
  }
  median_pred <- q[, 50L]
  .as_tidy_frame(data.frame(
    .pred = median_pred,
    .pred_lower = pmin(q[, object$lower_col] - correction,
                       median_pred),
    .pred_upper = pmax(q[, object$upper_col] + correction,
                       median_pred),
    check.names = FALSE
  ))
}

#' @param x A `kogumo_conformal` object.
#' @param ... Unused.
#' @rdname kogumo_conformal
#' @export
print.kogumo_conformal <- function(x, ...) {
  correction <- if (x$method == "cqr") {
    sprintf("correction %.4g", x$correction)
  } else {
    sprintf("%d group corrections from %.4g to %.4g", x$n_groups,
            min(x$corrections), max(x$corrections))
  }
  cat(sprintf(
    paste0("kogumo conformal fit (%s, alpha %.3g): %s, raw ",
           "calibration coverage %.3f on %d rows\n"),
    x$method, x$alpha, correction, x$raw_cal_coverage,
    x$n_calibration))
  invisible(x)
}

#' Caruana ensemble selection over kogumo fits
#'
#' Builds honest out-of-fold median predictions for each candidate
#' fit (each fold refit preserving that candidate's tier, estimator
#' count, context cap, seed, and current model weights, including
#' fine-tuned or diet-trained weights), then runs Caruana greedy
#' selection with replacement (`kogumo_caruana()`) on the median
#' predictions. The median is the selection target throughout, so
#' weights describe point-prediction skill, not interval skill.
#' Candidates are typically tiers, sometimes the same tier at
#' different context lengths or seeds.
#'
#' @param fits Named list of `kogumo_fit` objects. Unnamed entries
#'   are named by tier and position.
#' @param data Data frame or matrix the OOF pass runs on. Default
#'   is the first fit's stored context.
#' @param y Response vector, or the name of the response column in
#'   `data`. Not needed when `data` carries the response column of
#'   a formula fit.
#' @param folds Number of OOF folds, shared by every candidate.
#' @param blocked Contiguous folds for temporal data instead of
#'   shuffled folds.
#' @param seed Optional seed for fold assignment and estimator
#'   randomization. The caller's RNG state is restored afterwards.
#' @return Object of class `kogumo_ensemble` with the candidate
#'   `fits`, a `weights` frame (`candidate`, `weight`, `count`,
#'   sorted by weight), the ensemble `oof_rmse`, and named
#'   `single_rmse` per candidate. Read the weights with
#'   `kogumo_weights()`.
#' @export
kogumo_ensemble <- function(fits, data = NULL, y = NULL, folds = 5,
                            blocked = FALSE, seed = NULL) {
  if (!is.list(fits) || length(fits) < 1L) {
    stop("fits must be a non-empty list of kogumo_fit objects")
  }
  for (i in seq_along(fits)) {
    .kogumo_check_fit(fits[[i]], arg = sprintf("fits[[%d]]", i))
  }
  cand <- names(fits)
  if (is.null(cand)) cand <- rep("", length(fits))
  blank <- !nzchar(cand)
  if (any(blank)) {
    cand[blank] <- sprintf("%s_%d",
                           vapply(fits[blank], function(f) f$tier,
                                  character(1)),
                           which(blank))
  }
  cand <- make.unique(cand)
  names(fits) <- cand

  xy <- .kogumo_resolve_xy(fits[[1]], data, y)
  .kogumo_with_seed(seed, function() {
    fold_ids <- .kogumo_fold_ids(nrow(xy$x), folds, blocked)
    oof <- matrix(NA_real_, nrow = nrow(xy$x), ncol = length(fits),
                  dimnames = list(NULL, cand))
    for (i in seq_along(fits)) {
      fit <- fits[[i]]
      q <- .kogumo_oof_quantiles(xy$x, xy$y, fit$tier,
                                 fit$num_estimators,
                                 fit$weights_path, fold_ids,
                                 fit = fit)
      oof[, i] <- q[, 50L]
    }
    sel <- kogumo_caruana(oof, xy$y)
    order_idx <- order(-sel$weights, seq_along(sel$weights))
    weights <- .as_tidy_frame(data.frame(
      candidate = cand[order_idx],
      weight = unname(sel$weights[order_idx]),
      count = unname(sel$counts[order_idx]),
      stringsAsFactors = FALSE
    ))
    structure(
      list(fits = fits, weights = weights,
           weight_vector = sel$weights,
           oof_rmse = sel$oof_rmse,
           single_rmse = sel$single_rmse,
           oof_median = oof, fold = fold_ids,
           blocked = isTRUE(blocked)),
      class = "kogumo_ensemble"
    )
  })
}

#' Ensemble weights
#'
#' @param object A `kogumo_ensemble` object.
#' @return The weights frame: `candidate`, `weight` (sums to 1),
#'   and greedy pick `count`, sorted by weight. A candidate with
#'   weight zero added nothing given the others, however good it
#'   looked alone.
#' @export
kogumo_weights <- function(object) {
  if (!inherits(object, "kogumo_ensemble")) {
    stop("kogumo_weights() needs a kogumo_ensemble object from ",
         "kogumo_ensemble(), got ",
         paste(class(object), collapse = "/"))
  }
  object$weights
}

#' Predict with a kogumo ensemble
#'
#' Weighted combination of the member fits, skipping zero-weight
#' members. `"numeric"` is the weighted mean of member numeric
#' predictions, `"median"` the weighted average of member medians
#' (not the median of a mixture distribution), and `"quantile"`
#' the weighted average of member quantile matrices, column by
#' column.
#'
#' @param object A `kogumo_ensemble` object.
#' @param new_data Data frame or matrix of query features, in the
#'   shape the member fits accept.
#' @param type `"numeric"`, `"median"`, or `"quantile"`.
#' @param ... Unused.
#' @return Numeric vector, or 99-quantile matrix for `"quantile"`.
#' @rdname kogumo_ensemble
#' @export
predict.kogumo_ensemble <- function(object, new_data,
                                    type = c("numeric", "median",
                                             "quantile"),
                                    ...) {
  type <- match.arg(type)
  if (missing(new_data)) stop("new_data is required")
  weights <- object$weight_vector
  active <- weights > 0
  # Members built on a design matrix cannot read a raw data frame
  # that a formula member expects; hand those the design matrix.
  terms_fit <- NULL
  for (fit in object$fits) {
    if (!is.null(fit$terms)) { terms_fit <- fit; break }
  }
  design <- if (!is.null(terms_fit)) {
    .kogumo_new_data_matrix(terms_fit, new_data)
  }
  out <- NULL
  for (i in which(active)) {
    fit <- object$fits[[i]]
    member_data <- if (is.null(fit$terms) && !is.null(design)) {
      design
    } else {
      new_data
    }
    pred <- predict(fit, new_data = member_data, type = type)
    out <- if (is.null(out)) {
      weights[[i]] * pred
    } else {
      out + weights[[i]] * pred
    }
  }
  out
}

#' @param x A `kogumo_ensemble` object.
#' @param ... Unused.
#' @rdname kogumo_ensemble
#' @export
print.kogumo_ensemble <- function(x, ...) {
  w <- x$weights
  lines <- sprintf("  %s: weight %.3f (%d picks)", w$candidate,
                   w$weight, w$count)
  cat(sprintf(
    "kogumo ensemble: OOF RMSE %.4g (best single %.4g)\n%s\n",
    x$oof_rmse, min(x$single_rmse),
    paste(lines, collapse = "\n")))
  invisible(x)
}

#' Gated residual boosting of a kogumo fit
#'
#' Runs the measured gate before boosting: honest out-of-fold
#' predictions from the base fit's tier, a second OOF pass
#' predicting the base residuals (`y - .pred_median`), then
#' `kogumo_boost_gate()` and `kogumo_boost_shrinkage()` on those
#' OOF predictions. Boosting a tiny tabular foundation model with
#' itself works on iid tables (OOF residual correlation +0.10 to
#' +0.34 measured) and fails on temporal regime data (correlation
#' -0.34 measured); the gate is what separates the two,
#' so a refusal is a result, not an error. When the gate passes
#' and some shrinkage beats the base OOF RMSE, a residual fit is
#' built on the full data with the OOF residuals as target and
#' prediction adds `shrinkage` times its median. Otherwise
#' `residual_fit` is `NULL` and prediction is the base fit alone.
#'
#' @param object A `kogumo_fit` object, the base model. For the
#'   predict and print methods, a `kogumo_boost` object.
#' @param data Data frame or matrix the OOF passes run on. Default
#'   is the fit's stored context.
#' @param y Response vector, or the name of the response column in
#'   `data`. Not needed when `data` carries the response column of
#'   a formula fit.
#' @param folds Number of OOF folds, shared by both passes.
#' @param blocked Contiguous folds for temporal data instead of
#'   shuffled folds.
#' @param min_corr Minimum OOF residual correlation required to
#'   boost, passed to `kogumo_boost_gate()`.
#' @param seed Optional seed for fold assignment and estimator
#'   randomization. The caller's RNG state is restored afterwards.
#' @param residual Residual learner: `"self"` (default, kogumo
#'   boosting itself) or `"hgb"` (vendored histogram gradient
#'   boosting tree corrector, `kogumo_hgb()`). On the census income
#'   many-table testbed the tree corrector captured about six times
#'   the pinball gain of self-boosting (held-state pinball 0.17350
#'   to 0.1707 vs 0.17306); it is opt-in because it changes the
#'   model from a pure tabular foundation model to kogumo plus
#'   trees. The gate applies either way, and one gated round is the
#'   whole effect: second-round OOF residual predictions
#'   anti-correlate on the testbeds measured.
#' @param shrinkage `"auto"` (default, chosen on OOF RMSE) or a
#'   fixed number in \[0, 1\]. A fixed shrinkage does not override
#'   a refusing gate. Mirrors Python.
#' @param hgb_max_iter,hgb_learning_rate,hgb_max_leaf_nodes
#'   Tree corrector hyperparameters when `residual = "hgb"`,
#'   defaults 200, 0.06, 31, mirroring Python `HGBRegressor`.
#' @param oof_num_estimators Estimators for the base OOF pass only.
#'   `NULL` (default) inherits the fit's `num_estimators`, so OOF
#'   and predict use the same-size ensemble. A smaller value is an
#'   explicit speed approximation: residuals, gate, and shrinkage
#'   are estimated on the reduced predictor while prediction keeps
#'   the full count, and the residual pass always runs at the full
#'   count. Evidence is narrow: an hgb residual delta fit against
#'   2-estimator OOF transferred to an 8-estimator ensemble on 28
#'   atto TabArena splits (geo RMSE ratio 0.9794, 15 wins, 0
#'   losses, 13 ties). No evidence covers self-boost residual
#'   passes, Caruana, conformal, calibration, or classification.
#' @return Object of class `kogumo_boost` with the `base` fit (also
#'   `fit`), `residual_fit` or `NULL`, the `gate` result,
#'   `resid_corr`, chosen `shrinkage`, `active`, `residual`,
#'   `num_estimators`, `oof_num_estimators`, and OOF RMSE before
#'   (`base_oof_rmse`) and after (`oof_rmse`) boosting.
#' @export
kogumo_boost <- function(object, data = NULL, y = NULL, folds = 5,
                         blocked = FALSE, min_corr = 0,
                         seed = NULL,
                         residual = c("self", "hgb"),
                         shrinkage = "auto",
                         hgb_max_iter = 200,
                         hgb_learning_rate = 0.06,
                         hgb_max_leaf_nodes = 31,
                         oof_num_estimators = NULL) {
  .kogumo_check_fit(object)
  residual <- match.arg(residual)
  if (!identical(shrinkage, "auto") &&
      !(is.numeric(shrinkage) && length(shrinkage) == 1L &&
        is.finite(shrinkage) && shrinkage >= 0 && shrinkage <= 1)) {
    stop("shrinkage must be \"auto\" or a number in [0, 1]")
  }
  oof_count <- if (is.null(oof_num_estimators)) {
    object$num_estimators
  } else {
    .kogumo_check_count(oof_num_estimators, "oof_num_estimators")
  }
  xy <- .kogumo_resolve_xy(object, data, y)
  .kogumo_with_seed(seed, function() {
    fold_ids <- .kogumo_fold_ids(nrow(xy$x), folds, blocked)
    base_q <- .kogumo_oof_quantiles(xy$x, xy$y, object$tier,
                                    oof_count,
                                    object$weights_path, fold_ids,
                                    fit = object)
    base_oof <- base_q[, 50L]
    residuals <- xy$y - base_oof
    resid_oof <- if (residual == "hgb") {
      out <- numeric(nrow(xy$x))
      for (k in sort(unique(fold_ids))) {
        held <- fold_ids == k
        fold_fit <- kogumo_hgb(
          xy$x[!held, , drop = FALSE], residuals[!held],
          max_iter = hgb_max_iter,
          learning_rate = hgb_learning_rate,
          max_leaf_nodes = hgb_max_leaf_nodes)
        out[held] <- predict(fold_fit,
                             new_data = xy$x[held, , drop = FALSE])
      }
      out
    } else {
      resid_q <- .kogumo_oof_quantiles(xy$x, residuals, object$tier,
                                       object$num_estimators,
                                       object$weights_path, fold_ids,
                                       fit = object)
      resid_q[, 50L]
    }
    gate <- kogumo_boost_gate(base_oof, resid_oof, xy$y,
                              min_corr = min_corr)
    shrink <- kogumo_boost_shrinkage(base_oof, resid_oof, xy$y)
    chosen <- if (identical(shrinkage, "auto")) {
      shrink$lr
    } else {
      as.numeric(shrinkage)
    }
    oof_rmse_chosen <- .kogumo_rmse(base_oof + chosen * resid_oof,
                                    xy$y)
    active <- isTRUE(gate$boost) && chosen > 0
    residual_fit <- if (active) {
      if (residual == "hgb") {
        kogumo_hgb(xy$x, residuals, max_iter = hgb_max_iter,
                   learning_rate = hgb_learning_rate,
                   max_leaf_nodes = hgb_max_leaf_nodes)
      } else {
        .kogumo_refit_like(object, xy$x, residuals)
      }
    }
    structure(
      list(base = object, fit = object,
           residual_fit = residual_fit, residual = residual,
           gate = gate, resid_corr = gate$resid_corr,
           shrinkage = chosen, shrinkage_detail = shrink,
           active = active,
           num_estimators = object$num_estimators,
           oof_num_estimators = oof_count,
           base_oof_rmse = shrink$base_rmse,
           oof_rmse = if (active) oof_rmse_chosen else shrink$base_rmse,
           fold = fold_ids, blocked = isTRUE(blocked)),
      class = "kogumo_boost"
    )
  })
}

#' Predict with a gated boosting fit
#'
#' Base prediction plus `shrinkage` times the residual fit's median
#' prediction when the gate passed; the base prediction alone when
#' boosting was refused. For `type = "numeric"` the base term is
#' the quantile mean and the residual term is still its median.
#'
#' @param new_data Data frame or matrix of query features, in the
#'   shape the base fit accepts.
#' @param type `"numeric"` or `"median"`.
#' @param ... Unused.
#' @return Numeric vector.
#' @rdname kogumo_boost
#' @export
predict.kogumo_boost <- function(object, new_data,
                                 type = c("numeric", "median"),
                                 ...) {
  type <- match.arg(type)
  if (missing(new_data)) stop("new_data is required")
  base_pred <- predict(object$base, new_data = new_data, type = type)
  if (!isTRUE(object$active) || is.null(object$residual_fit)) {
    return(base_pred)
  }
  design <- .kogumo_new_data_matrix(object$base, new_data)
  resid_data <- if (!is.null(design)) design else new_data
  resid_pred <- if (inherits(object$residual_fit, "kogumo_hgb")) {
    predict(object$residual_fit, new_data = resid_data)
  } else {
    predict(object$residual_fit, new_data = resid_data,
            type = "median")
  }
  base_pred + object$shrinkage * resid_pred
}

#' @param x A `kogumo_boost` object.
#' @param ... Unused.
#' @rdname kogumo_boost
#' @export
print.kogumo_boost <- function(x, ...) {
  if (!is.null(x$oof_num_estimators) &&
      !is.null(x$num_estimators) &&
      x$oof_num_estimators != x$num_estimators) {
    cat(sprintf(
      paste0("note: base OOF used %d estimators, predict uses %d ",
             "(opt-in speed approximation)\n"),
      x$oof_num_estimators, x$num_estimators))
  }
  if (isTRUE(x$active)) {
    cat(sprintf(
      paste0("kogumo boost: active, residual correlation %.3f, ",
             "shrinkage %.2f, OOF RMSE %.4g to %.4g\n"),
      x$resid_corr, x$shrinkage, x$base_oof_rmse, x$oof_rmse))
  } else if (is.finite(x$resid_corr) && x$resid_corr <= 0) {
    cat(sprintf(
      paste0("kogumo boost: refused, residuals anti-correlate ",
             "(r = %.3f); predictions are the base model only\n"),
      x$resid_corr))
  } else if (isTRUE(x$gate$boost)) {
    cat(sprintf(
      paste0("kogumo boost: refused, no shrinkage beat the base ",
             "OOF RMSE (r = %.3f); predictions are the base ",
             "model only\n"),
      x$resid_corr))
  } else {
    cat(sprintf(
      paste0("kogumo boost: refused (%s, r = %.3f); predictions ",
             "are the base model only\n"),
      x$gate$reason, x$resid_corr))
  }
  invisible(x)
}
