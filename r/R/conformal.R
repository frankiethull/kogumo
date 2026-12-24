# SPDX-License-Identifier: Apache-2.0
# Native CQR and Mondrian conformal calibration on quantile matrices.
# No Python, no pyconformal dependency: CQR is one empirical quantile of
# conformity scores, Mondrian is CQR per group. Tested logic, base R.

# Finite-sample conformal quantile of scores at miscoverage alpha.
.conformal_quantile <- function(scores, alpha) {
  n <- length(scores)
  level <- min(1, ceiling((n + 1) * (1 - alpha)) / n)
  as.numeric(stats::quantile(scores, probs = level, names = FALSE,
                              type = 1))
}

#' Conformalized quantile regression (CQR) calibration
#'
#' @param q_cal Calibration quantile matrix, at least 2 columns; the
#'   columns named by `lower` and `upper` are used.
#' @param y_cal Calibration outcomes.
#' @param q_test Test quantile matrix, same columns as `q_cal`.
#' @param alpha Miscoverage level; 0.2 gives an 80% interval.
#' @param lower,upper Column indices of the lower and upper quantiles
#'   in the quantile matrices. Defaults assume 99 quantiles q001..q099
#'   and alpha 0.2 (columns 10 and 90 in 1-based indexing, p10/p90).
#' @return List with `lower`, `upper` interval bounds for test rows,
#'   the conformal `correction`, and calibration `coverage` of the raw
#'   interval.
#' @export
kogumo_conformal_cqr <- function(q_cal, y_cal, q_test, alpha = 0.2,
                                 lower = 10L, upper = 90L) {
  stopifnot(is.matrix(q_cal), is.matrix(q_test),
            length(y_cal) == nrow(q_cal),
            ncol(q_cal) == ncol(q_test), alpha > 0, alpha < 1)
  lo_cal <- q_cal[, lower]; hi_cal <- q_cal[, upper]
  scores <- pmax(lo_cal - y_cal, y_cal - hi_cal)
  correction <- .conformal_quantile(scores, alpha)
  list(
    lower = q_test[, lower] - correction,
    upper = q_test[, upper] + correction,
    correction = correction,
    raw_cal_coverage = mean(y_cal >= lo_cal & y_cal <= hi_cal)
  )
}

#' Mondrian CQR: separate conformal correction per group
#'
#' Groups are defined by calibration-set quantiles of a grouping
#' variable, typically the predicted median, so spike regimes get
#' their own correction. This is the fix for coverage collapsing in
#' the top price quintile while aggregate coverage looks fine.
#'
#' @inheritParams kogumo_conformal_cqr
#' @param group_cal Grouping variable for calibration rows.
#' @param group_test Grouping variable for test rows.
#' @param n_groups Number of groups, split at calibration quantiles.
#' @return List with `lower`, `upper`, per-group `corrections`, and
#'   the group `edges`.
#' @export
kogumo_conformal_mondrian <- function(q_cal, y_cal, q_test, group_cal,
                                      group_test, alpha = 0.2,
                                      lower = 10L, upper = 90L,
                                      n_groups = 5L) {
  stopifnot(length(group_cal) == nrow(q_cal),
            length(group_test) == nrow(q_test), n_groups >= 2L)
  edges <- as.numeric(stats::quantile(
    group_cal, probs = seq(0, 1, length.out = n_groups + 1L),
    names = FALSE))
  edges[1] <- -Inf; edges[length(edges)] <- Inf
  bin_cal <- cut(group_cal, breaks = edges, include.lowest = TRUE,
                 labels = FALSE)
  bin_test <- cut(group_test, breaks = edges, include.lowest = TRUE,
                  labels = FALSE)
  lo <- numeric(nrow(q_test)); hi <- numeric(nrow(q_test))
  corrections <- numeric(n_groups)
  for (g in seq_len(n_groups)) {
    m <- bin_cal == g; mt <- bin_test == g
    if (!any(m)) next
    fit <- kogumo_conformal_cqr(q_cal[m, , drop = FALSE], y_cal[m],
                                q_test[mt, , drop = FALSE],
                                alpha = alpha, lower = lower,
                                upper = upper)
    corrections[g] <- fit$correction
    if (any(mt)) { lo[mt] <- fit$lower; hi[mt] <- fit$upper }
  }
  list(lower = lo, upper = hi, corrections = corrections, edges = edges)
}
