# SPDX-License-Identifier: Apache-2.0
# Explainability for in-context models. A kogumo fit has no trained
# parameters to inspect: the context rows are the model, so these
# tools explain two different things. Query-side tools (permutation
# importance on query rows, PDP, ALE, occlusion) ask how predictions
# move when a query feature changes. Context-side tools (context
# permutation importance, leave-one-block-out influence, nearest
# context rows) ask how predictions move when the stored context
# changes, which is the question that has no analogue in a trained
# model. Frames come back as tibbles when tibble is available and
# as data frames with identical columns otherwise, matching
# tidy_extensions.R. Internal helpers from that file (.as_tidy_frame,
# .kogumo_with_seed, .kogumo_resolve_xy, and friends) are reused.
#
# Caveats that apply throughout, stated once here and again in the
# docs where they bite: correlated features split importance between
# them, so a low score can mean "redundant", not "unused".
# Occlusion contributions are not Shapley values and need not sum
# to anything. Context influence is not causal: removing rows that
# move a prediction does not show those rows caused the outcome.
# And when query rows are also context rows, the model has seen the
# answers, so every importance number is optimistic; held-out query
# data is the honest input.

# Feature names for display, falling back to x1, x2, ... when the
# fit was built on an unnamed matrix.
.kogumo_explain_names <- function(object, x = NULL) {
  names_out <- object$feature_names
  if (is.null(names_out) && !is.null(x)) names_out <- colnames(x)
  if (is.null(names_out)) {
    p <- if (!is.null(x)) ncol(x) else ncol(object$x_context)
    names_out <- paste0("x", seq_len(p))
  }
  names_out
}

# Query feature matrix from the shapes predict() accepts: a data
# frame under stored formula terms, or a feature frame or matrix
# aligned to the fit's feature names. Extra columns (for example a
# response column riding along) are dropped by the alignment when
# names are present.
.kogumo_query_matrix <- function(object, data) {
  if (is.null(data)) stop("data must not be NULL here")
  x <- if (!is.null(object$terms) && is.data.frame(data)) {
    .kogumo_terms_matrix(object$terms, data)$x
  } else {
    as.matrix(data)
  }
  if (!is.numeric(x)) stop("features must be numeric")
  x <- .kogumo_align_x(x, object$feature_names)
  if (nrow(x) < 1L) stop("data has no rows")
  x
}

# Mean pinball loss over all 99 quantile levels and all rows.
.kogumo_pinball <- function(q, y) {
  levels <- (1:99) / 100
  err <- y - q
  mean(pmax(sweep(err, 2L, levels, `*`),
            sweep(err, 2L, levels - 1, `*`)))
}

# Refit the same tier on altered context. Every refit in one call
# gets the same seed, so the estimator recipe (sign flips, column
# order) is identical across refits and differences come from the
# context change being measured, not from recipe noise. Callers
# pre-draw all permutations before refitting, because kogumo_use()
# reseeds the RNG stream.
.kogumo_refit_context <- function(object, x_context, y_context,
                                  seed) {
  fit <- kogumo_use(x_context, y_context, tier = object$tier,
                    num_estimators = object$num_estimators,
                    context_size = object$context_size,
                    weights_path = object$weights_path, seed = seed)
  if (!is.null(object$model) && !is.null(fit$model)) {
    .kogumo_restore_state(fit$model,
                          .kogumo_snapshot_state(object$model))
    fit$model$eval()
  }
  fit
}

# Resolve a feature given as a name or a column index.
.kogumo_feature_index <- function(object, feature, x) {
  feature_names <- .kogumo_explain_names(object, x)
  if (is.character(feature)) {
    if (length(feature) != 1L || !feature %in% feature_names) {
      stop("feature must be one of: ",
           paste(feature_names, collapse = ", "))
    }
    return(match(feature, feature_names))
  }
  if (length(feature) != 1L || !is.numeric(feature) ||
      feature != as.integer(feature) || feature < 1L ||
      feature > length(feature_names)) {
    stop("feature index must be a single integer in 1..",
         length(feature_names))
  }
  as.integer(feature)
}

# Print helper: plain sentence, then the head of the frame without
# the custom class so printing does not recurse.
.kogumo_print_frame <- function(x, sentence) {
  cat(sentence, "\n", sep = "")
  frame <- x
  class(frame) <- setdiff(class(frame),
                          c("kogumo_importance",
                            "kogumo_context_influence",
                            "kogumo_explanation"))
  print(utils::head(frame, 10L))
  invisible(x)
}

#' Permutation importance, query side and context side
#'
#' Permutes one feature at a time and measures how much prediction
#' error grows. `scope = "query"` permutes the feature in the query
#' rows and predicts with the fit as supplied: the usual permutation
#' importance, asking what the model reads off a new row.
#' `scope = "context"` permutes the feature in the stored context
#' rows instead, refits with `kogumo_use()` at the same tier,
#' estimator count, and weights, and predicts the original query
#' rows: it asks what the model learned from that column of the
#' context. The two can disagree, and the disagreement is the
#' interesting part for an in-context model. A feature can matter in
#' context (it shaped the learned mapping) while a single query
#' value barely moves predictions, or the reverse. `scope = "both"`
#' (or `c("query", "context")`) runs both.
#'
#' `data` and `y` give the query rows and their outcomes: a data
#' frame carrying the response column (found through the fit's
#' formula terms, or a column named `y`), a feature frame or matrix
#' plus a numeric `y`, or `y` as the name of the response column in
#' `data`. With `data = NULL` the query rows are the stored context
#' itself. That default is convenient and dishonest in a specific
#' way: query equals context leaks, the model has seen the answers,
#' and importance is optimistic, usually understating how much a
#' feature matters on genuinely new rows. Held-out data is
#' preferred whenever it exists.
#'
#' Error growth is reported two ways: RMSE of the predicted median,
#' and mean pinball loss over all 99 quantile levels, which scores
#' the whole predictive distribution. Each is averaged over
#' `n_repeats` permutations, with the standard deviation across
#' repeats alongside (`NA` when `n_repeats = 1`). The context-scope
#' baseline is an unpermuted-context refit under the same seed as
#' the permuted refits, so recipe randomization cancels; the
#' query-scope baseline is the fit as supplied. Correlated features
#' split importance: permuting one of a correlated pair leaves the
#' other to carry the signal, so both can look unimportant while
#' the pair is essential. Permutation also creates feature
#' combinations that never occur in real data, and the model is
#' being scored partly on those.
#'
#' @param object A `kogumo_fit` object.
#' @param data Query data frame or matrix, or `NULL` for the stored
#'   context (see Details for the leak warning).
#' @param y Query response: numeric vector, or the name of the
#'   response column in `data`. Not needed when `data` carries the
#'   response column of a formula fit, or when `data` is `NULL`.
#' @param scope `"query"`, `"context"`, or `"both"`.
#' @param n_repeats Permutations per feature and scope.
#' @param seed Optional seed for the permutations and for the
#'   context refits. The caller's RNG state is restored afterwards.
#' @return A `kogumo_importance` frame (tibble when available) with
#'   `feature`, `scope`, `rmse_increase`, `rmse_increase_std`,
#'   `pinball_increase`, and `pinball_increase_std`, sorted by
#'   decreasing `rmse_increase` within scope. Baseline errors are in
#'   the `baseline_rmse` and `baseline_pinball` attributes, named by
#'   scope.
#' @export
kogumo_importance <- function(object, data = NULL, y = NULL,
                              scope = c("query", "context", "both"),
                              n_repeats = 5, seed = NULL) {
  .kogumo_check_fit(object)
  if (length(scope) > 1L &&
      setequal(scope, c("query", "context"))) {
    scope <- "both"
  } else {
    scope <- match.arg(scope)
  }
  n_repeats <- .kogumo_check_count(n_repeats, "n_repeats")
  xy <- .kogumo_resolve_xy(object, data, y)
  x_query <- xy$x
  y_query <- xy$y
  feature_names <- .kogumo_explain_names(object, x_query)
  p <- ncol(x_query)
  scopes <- if (scope == "both") c("query", "context") else scope

  .kogumo_with_seed(seed, function() {
    # Pre-draw every permutation and the refit seed before any
    # refit reseeds the RNG stream.
    refit_seed <- sample.int(.Machine$integer.max, 1L)
    perm_query <- lapply(seq_len(p), function(j) {
      replicate(n_repeats, sample.int(nrow(x_query)),
                simplify = FALSE)
    })
    perm_context <- lapply(seq_len(p), function(j) {
      replicate(n_repeats, sample.int(nrow(object$x_context)),
                simplify = FALSE)
    })

    rows <- list()
    baseline_rmse <- c()
    baseline_pinball <- c()
    for (sc in scopes) {
      if (sc == "query") {
        q_base <- predict(object, new_data = x_query,
                          type = "quantile")
      } else {
        base_fit <- .kogumo_refit_context(
          object, object$x_context, object$y_context, refit_seed)
        q_base <- predict(base_fit, new_data = x_query,
                          type = "quantile")
      }
      base_rmse <- .kogumo_rmse(q_base[, 50L], y_query)
      base_pinball <- .kogumo_pinball(q_base, y_query)
      baseline_rmse[sc] <- base_rmse
      baseline_pinball[sc] <- base_pinball

      for (j in seq_len(p)) {
        rmse_inc <- numeric(n_repeats)
        pinball_inc <- numeric(n_repeats)
        if (sc == "query") {
          stacked <- do.call(rbind, lapply(
            seq_len(n_repeats), function(r) {
              x_perm <- x_query
              x_perm[, j] <- x_query[perm_query[[j]][[r]], j]
              x_perm
            }))
          q_perm <- predict(object, new_data = stacked,
                            type = "quantile")
          for (r in seq_len(n_repeats)) {
            take <- ((r - 1L) * nrow(x_query) + 1L):
              (r * nrow(x_query))
            q_r <- q_perm[take, , drop = FALSE]
            rmse_inc[r] <- .kogumo_rmse(q_r[, 50L], y_query) -
              base_rmse
            pinball_inc[r] <- .kogumo_pinball(q_r, y_query) -
              base_pinball
          }
        } else {
          for (r in seq_len(n_repeats)) {
            x_ctx <- object$x_context
            x_ctx[, j] <- object$x_context[perm_context[[j]][[r]], j]
            fit_perm <- .kogumo_refit_context(
              object, x_ctx, object$y_context, refit_seed)
            q_r <- predict(fit_perm, new_data = x_query,
                           type = "quantile")
            rmse_inc[r] <- .kogumo_rmse(q_r[, 50L], y_query) -
              base_rmse
            pinball_inc[r] <- .kogumo_pinball(q_r, y_query) -
              base_pinball
          }
        }
        rows[[length(rows) + 1L]] <- data.frame(
          feature = feature_names[j], scope = sc,
          rmse_increase = mean(rmse_inc),
          rmse_increase_std = if (n_repeats > 1L) {
            stats::sd(rmse_inc)
          } else {
            NA_real_
          },
          pinball_increase = mean(pinball_inc),
          pinball_increase_std = if (n_repeats > 1L) {
            stats::sd(pinball_inc)
          } else {
            NA_real_
          },
          stringsAsFactors = FALSE
        )
      }
    }

    frame <- do.call(rbind, rows)
    frame <- frame[order(match(frame$scope, scopes),
                         -frame$rmse_increase), , drop = FALSE]
    rownames(frame) <- NULL
    out <- .as_tidy_frame(frame)
    class(out) <- c("kogumo_importance", class(out))
    attr(out, "baseline_rmse") <- baseline_rmse
    attr(out, "baseline_pinball") <- baseline_pinball
    attr(out, "n_repeats") <- n_repeats
    out
  })
}

#' @rdname kogumo_importance
#' @param x A `kogumo_importance` frame.
#' @param ... Unused.
#' @export
print.kogumo_importance <- function(x, ...) {
  parts <- vapply(unique(x$scope), function(sc) {
    top <- x[x$scope == sc, ][1L, ]
    sprintf("%s scope: %s matters most, permuting it raises RMSE by %.4g",
            sc, top$feature, top$rmse_increase)
  }, character(1))
  .kogumo_print_frame(
    x, sprintf("kogumo permutation importance (%s).",
               paste(parts, collapse = "; ")))
}

#' Partial dependence and accumulated local effects
#'
#' `kogumo_pdp()` sweeps one feature over a quantile grid of its
#' values in `data` (the central 5% to 95% range, so the curve is
#' not drawn into extrapolation), sets every query row to each grid
#' value in turn, and averages the predictions. `kogumo_ale()` is
#' the accumulated local effects version on the predicted median:
#' the feature range is cut at quantile bin edges, each row in a
#' bin is predicted at both bin edges, the median differences are
#' averaged within bins, accumulated across bins, and centered so
#' the count-weighted mean effect is zero.
#'
#' PDP averages over the marginal distribution of the other
#' features, so with correlated features it scores combinations
#' that never occur and can credit the swept feature with a
#' correlate's effect. ALE only ever moves a row to the edges of
#' its own bin, which keeps combinations near the data, at the
#' price of noisier estimates in thin bins (watch `n`). Neither is
#' a causal effect of changing the feature in the world; both are
#' statements about the model's predictions. Query rows that are
#' also context rows leak in the usual way, so held-out `data` is
#' preferred.
#'
#' @param object A `kogumo_fit` object.
#' @param data Query data frame or matrix of features, in the shape
#'   `predict()` accepts.
#' @param feature Feature name or column index.
#' @param grid_size Number of grid points for `kogumo_pdp()`.
#' @param n_bins Number of quantile bins for `kogumo_ale()`. Tied
#'   values can reduce the number of bins actually used.
#' @return `kogumo_pdp()`: a `kogumo_pdp` frame with `grid`, `pred_median` (mean
#'   predicted median at that grid value), `pred_mean` (mean over
#'   rows of the quantile mean), and `interval_width` (mean
#'   q090 minus q010 width). `kogumo_ale()`: a `kogumo_ale` frame with
#'   `bin_center`, `effect` (centered accumulated effect on the
#'   predicted median), and `n` rows per bin. Tibbles when tibble
#'   is available, data frames otherwise.
#' @export
kogumo_pdp <- function(object, data, feature, grid_size = 20) {
  .kogumo_check_fit(object)
  grid_size <- .kogumo_check_count(grid_size, "grid_size", 2L)
  x <- .kogumo_query_matrix(object, data)
  j <- .kogumo_feature_index(object, feature, x)
  values <- x[, j]
  values <- values[is.finite(values)]
  if (length(values) < 2L) {
    stop("feature has fewer than two finite values in data")
  }
  grid <- unique(as.numeric(stats::quantile(
    values, probs = seq(0.05, 0.95, length.out = grid_size),
    names = FALSE)))
  stacked <- do.call(rbind, lapply(grid, function(g) {
    x_g <- x
    x_g[, j] <- g
    x_g
  }))
  q <- predict(object, new_data = stacked, type = "quantile")
  n <- nrow(x)
  frame <- do.call(rbind, lapply(seq_along(grid), function(i) {
    take <- ((i - 1L) * n + 1L):(i * n)
    q_i <- q[take, , drop = FALSE]
    data.frame(grid = grid[i],
               pred_median = mean(q_i[, 50L]),
               pred_mean = mean(rowMeans(q_i)),
               interval_width = mean(q_i[, 90L] - q_i[, 10L]))
  }))
  out <- .as_tidy_frame(frame)
  class(out) <- c("kogumo_pdp", class(out))
  attr(out, "feature") <- .kogumo_explain_names(object, x)[j]
  out
}

#' @rdname kogumo_pdp
#' @export
kogumo_ale <- function(object, data, feature, n_bins = 10) {
  .kogumo_check_fit(object)
  n_bins <- .kogumo_check_count(n_bins, "n_bins", 2L)
  x <- .kogumo_query_matrix(object, data)
  j <- .kogumo_feature_index(object, feature, x)
  values <- x[, j]
  finite <- is.finite(values)
  if (sum(finite) < 2L) {
    stop("feature has fewer than two finite values in data")
  }
  edges <- unique(as.numeric(stats::quantile(
    values[finite], probs = seq(0, 1, length.out = n_bins + 1L),
    names = FALSE)))
  if (length(edges) < 2L) {
    stop("feature is constant in data; ALE needs a range")
  }
  bins <- length(edges) - 1L
  assignment <- rep(NA_integer_, nrow(x))
  assignment[finite] <- findInterval(values[finite], edges,
                                     rightmost.closed = TRUE,
                                     all.inside = TRUE)
  counts <- tabulate(assignment[finite], nbins = bins)

  # One batched predict: every finite row at its bin's left edge,
  # then every finite row at its bin's right edge.
  rows <- which(finite)
  x_left <- x[rows, , drop = FALSE]
  x_right <- x[rows, , drop = FALSE]
  x_left[, j] <- edges[assignment[rows]]
  x_right[, j] <- edges[assignment[rows] + 1L]
  med <- predict(object, new_data = rbind(x_left, x_right),
                 type = "median")
  diffs <- med[length(rows) + seq_along(rows)] -
    med[seq_along(rows)]
  local <- vapply(seq_len(bins), function(b) {
    in_bin <- assignment[rows] == b
    if (any(in_bin)) mean(diffs[in_bin]) else 0
  }, numeric(1))
  effect <- cumsum(local)
  if (sum(counts) > 0L) {
    effect <- effect - sum(effect * counts) / sum(counts)
  }
  out <- .as_tidy_frame(data.frame(
    bin_center = (edges[-length(edges)] + edges[-1L]) / 2,
    effect = effect,
    n = counts
  ))
  class(out) <- c("kogumo_ale", class(out))
  attr(out, "feature") <- .kogumo_explain_names(object, x)[j]
  out
}

#' Context influence and nearest context rows
#'
#' `kogumo_context_influence()` asks which parts of the stored
#' context the predictions for `new_data` actually lean on. The
#' context rows are shuffled under `seed`, cut into `n_blocks`
#' near-equal blocks, and the model is refit with
#' `kogumo_use()` (same tier, estimator count, and weights) leaving
#' one block out at a time. The reported shift is the change in
#' predicted median for the query rows against a full-context refit
#' under the same seed, so recipe randomization cancels. Query rows
#' are capped at the first 32, with a warning, because every block
#' costs a refit and a predict.
#'
#' Read the result as sensitivity, not attribution, and not
#' causation. Blocks are random mixtures of rows, so influence is
#' diluted across blocks: a block that moves predictions holds rows
#' the model leans on, but a quiet block does not prove its rows
#' are irrelevant, only that the remaining context covers for them.
#' Removing rows that move a prediction also says nothing about
#' whether those rows caused the outcome being predicted.
#'
#' `kogumo_nearest_context()` is the row-level companion: for each
#' query row, the `k` closest context rows in standardized feature
#' space (context mean and standard deviation per feature, missing
#' values imputed with the context median for the distance
#' computation only). It shows which stored examples a prediction
#' sits among, and what their outcomes were. Nearest in feature
#' space is not the same as influential in the model, and neither
#' is causal.
#'
#' @param object A `kogumo_fit` object.
#' @param new_data Query data frame or matrix of features, in the
#'   shape `predict()` accepts.
#' @param n_blocks Number of context blocks for
#'   `kogumo_context_influence()`.
#' @param seed Optional seed for the context shuffle and the
#'   refits. The caller's RNG state is restored afterwards.
#' @param k Number of nearest context rows per query row for
#'   `kogumo_nearest_context()`, capped at the context size with a
#'   warning.
#' @return `kogumo_context_influence()`: a
#'   `kogumo_context_influence` frame with `block`, `block_size`,
#'   `mean_abs_shift`, and `max_abs_shift` (median shift across the
#'   query rows, absolute), sorted by decreasing `mean_abs_shift`.
#'   `kogumo_nearest_context()`: a frame with `query_row`, `rank`,
#'   `context_row` (row number in the stored context), `distance`,
#'   and `y_context`. Tibbles when tibble is available, data frames
#'   otherwise.
#' @export
kogumo_context_influence <- function(object, new_data,
                                     n_blocks = 10, seed = NULL) {
  .kogumo_check_fit(object)
  n_blocks <- .kogumo_check_count(n_blocks, "n_blocks", 2L)
  n_context <- nrow(object$x_context)
  if (n_blocks > n_context) {
    stop("n_blocks cannot exceed the ", n_context, " context rows")
  }
  x_query <- .kogumo_query_matrix(object, new_data)
  if (nrow(x_query) > 32L) {
    warning("capping query at the first 32 rows for context ",
            "influence; subset new_data to choose other rows")
    x_query <- x_query[seq_len(32L), , drop = FALSE]
  }

  .kogumo_with_seed(seed, function() {
    refit_seed <- sample.int(.Machine$integer.max, 1L)
    shuffled <- sample.int(n_context)
    block_id <- integer(n_context)
    block_id[shuffled] <- as.integer(
      floor((seq_len(n_context) - 1) * n_blocks / n_context)) + 1L

    base_fit <- .kogumo_refit_context(
      object, object$x_context, object$y_context, refit_seed)
    base_median <- predict(base_fit, new_data = x_query,
                           type = "median")
    rows <- lapply(seq_len(n_blocks), function(b) {
      keep <- block_id != b
      fit_b <- .kogumo_refit_context(
        object, object$x_context[keep, , drop = FALSE],
        object$y_context[keep], refit_seed)
      shift <- predict(fit_b, new_data = x_query,
                       type = "median") - base_median
      data.frame(block = b, block_size = sum(!keep),
                 mean_abs_shift = mean(abs(shift)),
                 max_abs_shift = max(abs(shift)))
    })
    frame <- do.call(rbind, rows)
    frame <- frame[order(-frame$mean_abs_shift), , drop = FALSE]
    rownames(frame) <- NULL
    out <- .as_tidy_frame(frame)
    class(out) <- c("kogumo_context_influence", class(out))
    attr(out, "baseline_median") <- base_median
    out
  })
}

#' @rdname kogumo_context_influence
#' @param x A `kogumo_context_influence` frame.
#' @param ... Unused.
#' @export
print.kogumo_context_influence <- function(x, ...) {
  top <- x[1L, ]
  .kogumo_print_frame(x, sprintf(
    paste0("kogumo context influence: leaving out block %d ",
           "(%d rows) moves predicted medians most, mean absolute ",
           "shift %.4g."),
    top$block, top$block_size, top$mean_abs_shift))
}

#' @rdname kogumo_context_influence
#' @export
kogumo_nearest_context <- function(object, new_data, k = 5) {
  .kogumo_check_fit(object)
  k <- .kogumo_check_count(k, "k")
  x_query <- .kogumo_query_matrix(object, new_data)
  x_context <- object$x_context
  if (k > nrow(x_context)) {
    warning("k capped at the ", nrow(x_context), " context rows")
    k <- nrow(x_context)
  }
  medians <- apply(x_context, 2L, function(col) {
    finite <- col[is.finite(col)]
    if (length(finite)) stats::median(finite) else 0
  })
  means <- apply(x_context, 2L, function(col) {
    finite <- col[is.finite(col)]
    if (length(finite)) mean(finite) else 0
  })
  sds <- apply(x_context, 2L, function(col) {
    finite <- col[is.finite(col)]
    value <- if (length(finite) > 1L) stats::sd(finite) else 0
    if (!is.finite(value) || value == 0) 1 else value
  })
  impute <- function(x) {
    for (j in seq_len(ncol(x))) {
      bad <- !is.finite(x[, j])
      if (any(bad)) x[bad, j] <- medians[j]
    }
    sweep(sweep(x, 2L, means), 2L, sds, `/`)
  }
  z_context <- impute(x_context)
  z_query <- impute(x_query)
  rows <- lapply(seq_len(nrow(z_query)), function(i) {
    distance <- sqrt(rowSums(sweep(z_context, 2L, z_query[i, ])^2))
    nearest <- order(distance)[seq_len(k)]
    data.frame(query_row = i, rank = seq_len(k),
               context_row = nearest,
               distance = distance[nearest],
               y_context = object$y_context[nearest])
  })
  .as_tidy_frame(do.call(rbind, rows))
}

#' Explain one prediction by occlusion
#'
#' Takes a single query row, predicts it, then re-predicts it with
#' each feature in turn replaced by a reference value (the feature
#' median in `reference`, or in the stored context when `reference`
#' is `NULL`). The contribution of a feature is the baseline
#' predicted median minus the occluded predicted median: positive
#' means the feature's actual value pulls the prediction up
#' relative to a typical value, negative means it pulls it down.
#' `interval_width_change` is the occluded q090 minus q010 width
#' minus the baseline width, so a positive value means the feature
#' was narrowing the interval.
#'
#' Occlusion is not Shapley. Contributions are computed one feature
#' at a time against a fixed reference, they interact (occluding
#' either of two correlated features alone may change little while
#' occluding both changes a lot), and they need not sum to the
#' difference between the prediction and any baseline. Read them as
#' "what breaks if this one value were typical", ranked, not as a
#' decomposition of the prediction. The answer also depends on the
#' reference: medians of the stored context are the default, and a
#' reference drawn from a different regime gives a different, also
#' legitimate, explanation.
#'
#' @param object A `kogumo_fit` object.
#' @param new_data One-row data frame or matrix of features, in the
#'   shape `predict()` accepts. With more than one row, the first
#'   row is explained and a warning is issued.
#' @param reference Data frame or matrix whose feature medians are
#'   the occlusion reference values, or `NULL` for the stored
#'   context medians.
#' @return A `kogumo_explanation` frame with `feature`, `value`,
#'   `reference`, `contribution`, and `interval_width_change`,
#'   sorted by decreasing absolute contribution. The baseline
#'   predicted median and q010/q090 interval are in the
#'   `baseline_median`, `baseline_lower`, and `baseline_upper`
#'   attributes. A tibble when tibble is available, a data frame
#'   otherwise.
#' @export
kogumo_explain <- function(object, new_data, reference = NULL) {
  .kogumo_check_fit(object)
  x <- .kogumo_query_matrix(object, new_data)
  if (nrow(x) > 1L) {
    warning("kogumo_explain() explains one row; using the first ",
            "of ", nrow(x), " rows")
    x <- x[1L, , drop = FALSE]
  }
  feature_names <- .kogumo_explain_names(object, x)
  reference_values <- if (is.null(reference)) {
    apply(object$x_context, 2L, function(col) {
      finite <- col[is.finite(col)]
      if (length(finite)) stats::median(finite) else NA_real_
    })
  } else {
    x_ref <- .kogumo_query_matrix(object, reference)
    apply(x_ref, 2L, function(col) {
      finite <- col[is.finite(col)]
      if (length(finite)) stats::median(finite) else NA_real_
    })
  }
  p <- ncol(x)
  occluded <- do.call(rbind, lapply(seq_len(p), function(j) {
    x_j <- x
    x_j[1L, j] <- reference_values[j]
    x_j
  }))
  q <- predict(object, new_data = rbind(x, occluded),
               type = "quantile")
  baseline_median <- q[1L, 50L]
  baseline_width <- q[1L, 90L] - q[1L, 10L]
  q_occ <- q[-1L, , drop = FALSE]
  frame <- data.frame(
    feature = feature_names,
    value = as.numeric(x[1L, ]),
    reference = as.numeric(reference_values),
    contribution = baseline_median - q_occ[, 50L],
    interval_width_change = (q_occ[, 90L] - q_occ[, 10L]) -
      baseline_width,
    stringsAsFactors = FALSE
  )
  frame <- frame[order(-abs(frame$contribution)), , drop = FALSE]
  rownames(frame) <- NULL
  out <- .as_tidy_frame(frame)
  class(out) <- c("kogumo_explanation", class(out))
  attr(out, "baseline_median") <- baseline_median
  attr(out, "baseline_lower") <- q[1L, 10L]
  attr(out, "baseline_upper") <- q[1L, 90L]
  out
}

#' @rdname kogumo_explain
#' @param x A `kogumo_explanation` frame.
#' @param ... Unused.
#' @export
print.kogumo_explanation <- function(x, ...) {
  top <- x[1L, ]
  .kogumo_print_frame(x, sprintf(
    paste0("kogumo explanation: predicted median %.4g, q010-q090 ",
           "interval [%.4g, %.4g]; %s contributes most (%+.4g ",
           "against its reference value)."),
    attr(x, "baseline_median"), attr(x, "baseline_lower"),
    attr(x, "baseline_upper"), top$feature, top$contribution))
}

#' Calibration of quantile predictions
#'
#' Pure arithmetic on a quantile matrix, no model involved: feed it
#' held-out outcomes and the 99-quantile predictions for those rows
#' (from `predict(..., type = "quantile")`, out-of-fold predictions,
#' or anywhere else) and it reports whether the predictive
#' distribution is honest. Coverage is the share of outcomes inside
#' the q010-q090 interval, nominal 0.8. Median bias is the mean of
#' predicted median minus outcome, so positive means systematic
#' overprediction. The by-group frame splits rows into `n_groups`
#' groups by predicted median, because aggregate coverage can look
#' fine while one regime (the top price quintile, say) badly
#' undercovers. PIT values are the predictive CDF at the outcome,
#' interpolated linearly between quantile levels 0.01 to 0.99 with
#' the end segments extrapolated and the result clipped to 0..1;
#' calibrated predictions give PIT values uniform on 0..1, so the
#' decile counts should be near equal and the mean near 0.5. A
#' U-shaped decile profile means intervals are too narrow, a hump
#' in the middle means too wide, a slope means bias. Pinball loss
#' is reported at levels 0.1, 0.25, 0.5, 0.75, and 0.9 for
#' comparing forecasters level by level.
#'
#' Calibration measured on context rows is not calibration: the
#' model has seen those answers and coverage will flatter it. Use
#' held-out or out-of-fold predictions.
#'
#' @param y Numeric vector of held-out outcomes.
#' @param quantiles Numeric matrix with one row per outcome and 99
#'   columns, quantile levels 0.01 to 0.99 in order.
#' @param n_groups Groups by predicted median for the by-group
#'   frame. Tied medians can reduce the number of groups used.
#' @return Object of class `kogumo_calibration`: a list with `n`,
#'   `coverage`, `median_bias`, `by_group` (frame with `group`,
#'   `n`, `coverage`, `median_bias`, `mean_width`), `pit_mean`,
#'   `pit_deciles` (frame with `decile`, `n`, `proportion`), and
#'   `pinball` (frame with `level` and `pinball`).
#' @export
kogumo_calibration <- function(y, quantiles, n_groups = 10) {
  y <- as.numeric(y)
  quantiles <- as.matrix(quantiles)
  if (!is.numeric(quantiles) || ncol(quantiles) != 99L) {
    stop("quantiles must be a numeric matrix with 99 columns")
  }
  if (nrow(quantiles) != length(y)) {
    stop("y and quantiles row count mismatch")
  }
  if (length(y) < 1L || any(!is.finite(y))) {
    stop("y must be finite and non-empty")
  }
  n_groups <- .kogumo_check_count(n_groups, "n_groups", 2L)
  n <- length(y)
  median_pred <- quantiles[, 50L]
  lower <- quantiles[, 10L]
  upper <- quantiles[, 90L]
  covered <- y >= lower & y <= upper

  edges <- unique(as.numeric(stats::quantile(
    median_pred, probs = seq(0, 1, length.out = n_groups + 1L),
    names = FALSE)))
  group <- if (length(edges) < 2L) {
    rep(1L, n)
  } else {
    findInterval(median_pred, edges, rightmost.closed = TRUE,
                 all.inside = TRUE)
  }
  by_group <- do.call(rbind, lapply(sort(unique(group)),
                                    function(g) {
    take <- group == g
    data.frame(group = g, n = sum(take),
               coverage = mean(covered[take]),
               median_bias = mean(median_pred[take] - y[take]),
               mean_width = mean(upper[take] - lower[take]))
  }))

  levels <- (1:99) / 100
  pit <- vapply(seq_len(n), function(i) {
    q_row <- quantiles[i, ]
    idx <- findInterval(y[i], q_row)
    value <- if (idx == 0L) {
      denom <- q_row[2L] - q_row[1L]
      if (denom > 0) {
        levels[1L] + (y[i] - q_row[1L]) * 0.01 / denom
      } else {
        levels[1L]
      }
    } else if (idx >= 99L) {
      denom <- q_row[99L] - q_row[98L]
      if (denom > 0) {
        levels[99L] + (y[i] - q_row[99L]) * 0.01 / denom
      } else {
        levels[99L]
      }
    } else {
      denom <- q_row[idx + 1L] - q_row[idx]
      if (denom > 0) {
        levels[idx] + (y[i] - q_row[idx]) * 0.01 / denom
      } else {
        levels[idx] + 0.005
      }
    }
    min(1, max(0, value))
  }, numeric(1))
  decile <- pmin(10L, floor(pit * 10) + 1L)
  counts <- tabulate(decile, nbins = 10L)
  pit_deciles <- data.frame(decile = 1:10, n = counts,
                            proportion = counts / n)

  pinball_levels <- c(0.1, 0.25, 0.5, 0.75, 0.9)
  pinball <- data.frame(
    level = pinball_levels,
    pinball = vapply(pinball_levels, function(level) {
      err <- y - quantiles[, as.integer(round(level * 100))]
      mean(pmax(level * err, (level - 1) * err))
    }, numeric(1))
  )

  structure(
    list(n = n,
         coverage = mean(covered),
         median_bias = mean(median_pred - y),
         by_group = .as_tidy_frame(by_group),
         pit_mean = mean(pit),
         pit_deciles = .as_tidy_frame(pit_deciles),
         pinball = .as_tidy_frame(pinball)),
    class = "kogumo_calibration"
  )
}

#' @rdname kogumo_calibration
#' @param x A `kogumo_calibration` object.
#' @param ... Unused.
#' @export
print.kogumo_calibration <- function(x, ...) {
  worst <- x$by_group[which.min(x$by_group$coverage), ]
  cat(sprintf(
    paste0("kogumo calibration on %d rows: q010-q090 coverage ",
           "%.3f (nominal 0.800), median bias %+.4g, PIT mean ",
           "%.3f (uniform is 0.500).\n"),
    x$n, x$coverage, x$median_bias, x$pit_mean))
  cat(sprintf(
    paste0("Weakest group by predicted median: group %d, ",
           "coverage %.3f on %d rows. PIT decile counts: %s.\n"),
    worst$group, worst$coverage, worst$n,
    paste(x$pit_deciles$n, collapse = ", ")))
  invisible(x)
}

# Feature frame and response for the DALEX and iml adapters, from
# the same data shapes kogumo_importance() accepts. The adapters
# hand the design matrix columns to the external package, so their
# predict functions bypass the fit's formula terms.
.kogumo_adapter_xy <- function(object, data, y) {
  xy <- .kogumo_extract_xy(data, y, terms = object$terms)
  xy$x <- .kogumo_align_x(xy$x, object$feature_names)
  colnames(xy$x) <- .kogumo_explain_names(object, xy$x)
  xy
}

.kogumo_adapter_predict <- function(model, newdata) {
  if (is.data.frame(newdata) && "y" %in% names(newdata) &&
      !"y" %in% model$feature_names) {
    newdata <- newdata[, setdiff(names(newdata), "y"),
                       drop = FALSE]
  }
  model$terms <- NULL
  predict(model, new_data = newdata, type = "median")
}

#' DALEX and iml adapters
#'
#' Bridges to the model-agnostic explanation ecosystems, for when
#' the native tools here are not enough and a DALEX or iml workflow
#' (break-down plots, Shapley values, their plotting) is wanted.
#' Both packages are optional (`Suggests` only): if the package is
#' not installed the adapter stops with an error naming the
#' `install.packages()` call, and nothing else in kogumo needs
#' them.
#'
#' `kogumo_dalex()` returns `DALEX::explain()` on the fit with a
#' predict function returning the predicted median.
#' `kogumo_iml()` returns an `iml::Predictor` built the same way,
#' with the response carried as a `y` column of the data frame
#' (renamed if a feature is already called `y`). The iml
#' constructor signature used here is
#' `Predictor$new(model, data, y, predict.function)` with
#' `predict.function(model, newdata)` returning a numeric vector;
#' it is written defensively (a stray response column in `newdata`
#' is dropped before predicting) but has not been exercised against
#' every iml version, so treat the first call after an iml upgrade
#' as a smoke test.
#'
#' Both adapters explain the predicted median only. The quantile
#' distribution, and everything context-side, stays with the native
#' tools. `data` and `y` follow `kogumo_importance()`: a data frame
#' carrying the response column, or a feature frame plus a numeric
#' `y`, or `y` naming the response column. Held-out data is
#' preferred for the same leak reason as everywhere else here.
#'
#' @param object A `kogumo_fit` object.
#' @param data Data frame or matrix of features, with the response
#'   column or paired with `y`.
#' @param y Response: numeric vector, or the name of the response
#'   column in `data`. Not needed when `data` carries the response
#'   column of a formula fit.
#' @param label Explainer label passed to `DALEX::explain()`.
#' @return A DALEX explainer object, or an iml `Predictor` object.
#' @export
kogumo_dalex <- function(object, data, y = NULL, label = "kogumo") {
  .kogumo_check_fit(object)
  if (!requireNamespace("DALEX", quietly = TRUE)) {
    stop("DALEX is not installed; install it with ",
         "install.packages(\"DALEX\") to use kogumo_dalex()")
  }
  xy <- .kogumo_adapter_xy(object, data, y)
  DALEX::explain(
    model = object,
    data = as.data.frame(xy$x),
    y = xy$y,
    predict_function = .kogumo_adapter_predict,
    label = label
  )
}

#' @rdname kogumo_dalex
#' @export
kogumo_iml <- function(object, data, y = NULL) {
  .kogumo_check_fit(object)
  if (!requireNamespace("iml", quietly = TRUE)) {
    stop("iml is not installed; install it with ",
         "install.packages(\"iml\") to use kogumo_iml()")
  }
  xy <- .kogumo_adapter_xy(object, data, y)
  frame <- as.data.frame(xy$x)
  response <- "y"
  if (response %in% names(frame)) {
    response <- ".kogumo_y"
    while (response %in% names(frame)) {
      response <- paste0(".", response)
    }
  }
  frame[[response]] <- xy$y
  iml::Predictor$new(
    model = object,
    data = frame,
    y = response,
    predict.function = .kogumo_adapter_predict
  )
}
