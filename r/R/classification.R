# SPDX-License-Identifier: Apache-2.0
# Classification helpers for kogumo, up to 10 labels. Same shrunk
# Kumo Tabular Small backbone as regression with the upstream
# 10-class head; binary is the K = 2 special case. Nano
# classification weights are published and download by default;
# atto is in training and stays adapter-first: a local safetensors
# checkpoint or an injected
# backend function plugs in when they land, and
# kogumo_stub_backend() keeps every helper testable meanwhile.
#
# The helper surface mirrors regression, translated: quantiles
# become calibrated probabilities, pinball becomes log loss (Brier
# secondary, AUC tertiary), conformal intervals become conformal
# prediction sets (APS/RAPS), residual boosting becomes gated
# log-odds boosting (binary logistic hgb.cpp core, one booster per
# class one-vs-rest for multiclass), Caruana selection runs on log
# loss, and fine-tuning / distillation / stage-3 diet use
# cross-entropy with held-out-table log-loss selection.
#
# Honesty rules carry over: calibration, gating, ensemble
# selection, and conformal scores rest on out-of-fold or held-out
# probabilities, never in-context predictions. Log loss is the
# selection metric; accuracy on imbalanced data is a trap.
# Calibrate before thresholding, state costs before thresholds.
#
# R codes are 1..K (factor levels), the documented 1-based
# counterpart of Python's 0..K-1.

.kogumo_max_classes <- 10L
.kogumo_eps <- 1e-15

#' Encode labels as 1..K codes
#' @param y Label vector (factor, character, or numeric).
#' @param classes Optional class levels in order.
#' @return List with `codes` and `classes`.
#' @export
kogumo_encode_labels <- function(y, classes = NULL) {
  if (is.factor(y)) {
    if (is.null(classes)) classes <- levels(y)
    y <- as.character(y)
    classes <- as.character(classes)
  }
  if (is.null(classes)) classes <- sort(unique(y))
  if (length(classes) < 2L || length(classes) > .kogumo_max_classes) {
    stop("kogumo classification supports 2 to ",
         .kogumo_max_classes, " classes, got ", length(classes))
  }
  codes <- match(y, classes)
  if (anyNA(codes)) {
    stop("y contains labels not in classes: ",
         paste(unique(y[is.na(codes)]), collapse = ", "))
  }
  list(codes = as.integer(codes), classes = classes)
}

.kogumo_validate_proba <- function(proba, n_classes = NULL) {
  proba <- as.matrix(proba)
  if (!is.numeric(proba) || nrow(proba) < 1L) {
    stop("proba must be a numeric matrix")
  }
  if (ncol(proba) < 2L || ncol(proba) > .kogumo_max_classes) {
    stop("proba must have 2 to ", .kogumo_max_classes,
         " columns, got ", ncol(proba))
  }
  if (!is.null(n_classes) && ncol(proba) != n_classes) {
    stop("proba has ", ncol(proba), " columns, expected ", n_classes)
  }
  if (any(!is.finite(proba))) stop("proba contains NA or Inf")
  if (any(proba < -1e-9)) stop("proba contains negative entries")
  proba <- pmax(proba, 0)
  sums <- rowSums(proba)
  if (any(sums <= 0)) stop("proba has a row summing to zero")
  proba / sums
}

.kogumo_softmax <- function(logits, temperature = 1) {
  z <- logits / temperature
  z <- z - apply(z, 1L, max)
  e <- exp(z)
  e / rowSums(e)
}

.kogumo_codes_proba <- function(y, proba) {
  proba <- .kogumo_validate_proba(proba)
  k <- ncol(proba)
  codes <- if (is.numeric(y) && all(y == floor(y)) &&
               min(y) >= 1 && max(y) <= k) {
    as.integer(y)
  } else {
    kogumo_encode_labels(y)$codes
  }
  if (length(codes) != nrow(proba)) stop("y and proba length mismatch")
  list(codes = codes, proba = proba)
}

#' Classification log loss
#' @param y Labels or 1..K codes.
#' @param proba Probability matrix, columns in class order.
#' @param sample_weight Optional row weights.
#' @return Mean negative log probability of the true class.
#' @export
kogumo_log_loss <- function(y, proba, sample_weight = NULL) {
  cp <- .kogumo_codes_proba(y, proba)
  losses <- -log(pmax(
    cp$proba[cbind(seq_along(cp$codes), cp$codes)], .kogumo_eps))
  if (is.null(sample_weight)) {
    mean(losses)
  } else {
    stats::weighted.mean(losses, sample_weight)
  }
}

#' Multiclass Brier score
#' @inheritParams kogumo_log_loss
#' @return Mean squared error against the one-hot truth.
#' @export
kogumo_brier <- function(y, proba) {
  cp <- .kogumo_codes_proba(y, proba)
  one_hot <- matrix(0, nrow(cp$proba), ncol(cp$proba))
  one_hot[cbind(seq_along(cp$codes), cp$codes)] <- 1
  mean(rowSums((cp$proba - one_hot)^2))
}

#' Reliability table for calibration eyeballing
#' @inheritParams kogumo_log_loss
#' @param n_bins Probability bins.
#' @return Data frame per class and bin, plus `class = "top"` rows.
#' @export
kogumo_reliability <- function(y, proba, n_bins = 10) {
  cp <- .kogumo_codes_proba(y, proba)
  codes <- cp$codes; proba <- cp$proba
  edges <- seq(0, 1, length.out = n_bins + 1L)
  rows <- list()
  add <- function(label, pred, observed) {
    bin <- pmin(pmax(findInterval(pred, edges[-c(1L, length(edges))],
                                  rightmost.closed = TRUE) + 1L, 1L),
                n_bins)
    for (b in seq_len(n_bins)) {
      mask <- bin == b
      if (!any(mask)) next
      rows[[length(rows) + 1L]] <<- data.frame(
        class = label, bin = b, bin_lower = edges[b],
        bin_upper = edges[b + 1L],
        mean_predicted = mean(pred[mask]),
        observed_frequency = mean(observed[mask]),
        count = sum(mask), stringsAsFactors = FALSE)
    }
  }
  top <- apply(proba, 1L, max)
  add("top", top, as.numeric(max.col(proba) == codes))
  for (k in seq_len(ncol(proba))) {
    add(as.character(k), proba[, k], as.numeric(codes == k))
  }
  do.call(rbind, rows)
}

#' Expected calibration error (top label)
#' @inheritParams kogumo_reliability
#' @return Count-weighted absolute calibration gap.
#' @export
kogumo_ece <- function(y, proba, n_bins = 10) {
  table <- kogumo_reliability(y, proba, n_bins = n_bins)
  top <- table[table$class == "top", ]
  sum(top$count / sum(top$count) *
        abs(top$mean_predicted - top$observed_frequency))
}

#' Macro one-vs-rest AUC
#' @inheritParams kogumo_log_loss
#' @return Mean per-class AUC.
#' @export
kogumo_auc_ovr <- function(y, proba) {
  cp <- .kogumo_codes_proba(y, proba)
  aucs <- vapply(seq_len(ncol(cp$proba)), function(k) {
    pos <- cp$proba[cp$codes == k, k]
    neg <- cp$proba[cp$codes != k, k]
    if (!length(pos) || !length(neg)) return(NA_real_)
    ranks <- rank(c(pos, neg), ties.method = "average")
    (sum(ranks[seq_along(pos)]) - length(pos) * (length(pos) + 1) / 2) /
      (length(pos) * length(neg))
  }, numeric(1))
  mean(aucs, na.rm = TRUE)
}

#' Classification metrics bundle
#' @inheritParams kogumo_reliability
#' @return List: log_loss, brier, ece, auc_ovr, accuracy,
#'   top2_accuracy (multiclass), n, n_classes.
#' @export
kogumo_classification_metrics <- function(y, proba, n_bins = 10) {
  cp <- .kogumo_codes_proba(y, proba)
  codes <- cp$codes; proba <- cp$proba
  order <- t(apply(-proba, 1L, order))
  metrics <- list(
    log_loss = kogumo_log_loss(codes, proba),
    brier = kogumo_brier(codes, proba),
    ece = kogumo_ece(codes, proba, n_bins = n_bins),
    auc_ovr = kogumo_auc_ovr(codes, proba),
    accuracy = mean(order[, 1L] == codes),
    n = length(codes), n_classes = ncol(proba))
  if (ncol(proba) > 2L) {
    metrics$top2_accuracy <- mean(
      order[, 1L] == codes | order[, 2L] == codes)
  }
  metrics
}

# -- calibration -------------------------------------------------------
# Temperature, vector scaling, Dirichlet, Platt/isotonic binary.
# method = "auto" picks by cross-validated log loss inside the
# calibration set, simpler methods win near-ties.

.kogumo_fit_temperature <- function(codes, proba) {
  logits <- log(pmax(proba, .kogumo_eps))
  grid <- c(0.25, 0.5, 0.75, seq(0.8, 3.0, length.out = 45),
            3.5, 4.0, 5.0)
  losses <- vapply(grid, function(t) {
    kogumo_log_loss(codes, .kogumo_softmax(logits, t))
  }, numeric(1))
  grid[which.min(losses)]
}

.kogumo_fit_linear_calibrator <- function(codes, proba, full,
                                          l2 = 1.0, steps = 300,
                                          lr = 0.1) {
  k <- ncol(proba)
  z <- log(pmax(proba, .kogumo_eps))
  z <- z - rowMeans(z)
  one_hot <- matrix(0, nrow(proba), k)
  one_hot[cbind(seq_along(codes), codes)] <- 1
  w <- if (full) diag(k) else rep(1, k)
  b <- numeric(k)
  n <- length(codes)
  for (step in seq_len(steps)) {
    logits <- if (full) z %*% w else sweep(z, 2L, w, `*`)
    logits <- sweep(logits, 2L, b, `+`)
    grad <- (.kogumo_softmax(logits) - one_hot) / n
    grad_b <- colSums(grad) + l2 * b / n
    if (full) {
      w <- w - lr * (t(z) %*% grad + l2 * (w - diag(k)) / n)
    } else {
      w <- w - lr * (colSums(z * grad) + l2 * (w - 1) / n)
    }
    b <- b - lr * grad_b
  }
  list(weights = if (full) w else diag(w), bias = b)
}

.kogumo_fit_platt <- function(codes, proba) {
  x <- log(pmax(proba[, 2L], .kogumo_eps) /
             pmax(proba[, 1L], .kogumo_eps))
  y <- as.numeric(codes == 2L)
  a <- 1; b <- 0
  for (iter in seq_len(50)) {
    prob <- stats::plogis(a * x + b)
    w <- pmax(prob * (1 - prob), 1e-9)
    grad <- c(sum((prob - y) * x), sum(prob - y))
    hess <- matrix(c(sum(w * x * x) + 1e-6, sum(w * x),
                     sum(w * x), sum(w) + 1e-6), 2L, 2L)
    step <- as.numeric(solve(hess, grad))
    a <- a - step[1L]; b <- b - step[2L]
    if (max(abs(step)) < 1e-10) break
  }
  c(a = a, b = b)
}

.kogumo_fit_isotonic <- function(codes, proba) {
  order <- order(proba[, 2L])
  x <- proba[order, 2L]
  y <- as.numeric(codes[order] == 2L)
  values <- numeric(0); weights <- numeric(0); starts <- integer(0)
  for (i in seq_along(y)) {
    values <- c(values, y[i]); weights <- c(weights, 1)
    starts <- c(starts, i)
    while (length(values) > 1L &&
           values[length(values) - 1L] > values[length(values)]) {
      m <- length(values)
      w <- weights[m - 1L] + weights[m]
      v <- (values[m - 1L] * weights[m - 1L] +
              values[m] * weights[m]) / w
      values <- c(values[-c(m - 1L, m)], v)
      weights <- c(weights[-c(m - 1L, m)], w)
      starts <- starts[-m]
    }
  }
  fitted <- numeric(length(y))
  bounds <- c(starts, length(y) + 1L)
  for (j in seq_along(values)) {
    fitted[bounds[j]:(bounds[j + 1L] - 1L)] <- values[j]
  }
  list(x = x, y = pmin(pmax(fitted, 0), 1))
}

.kogumo_fit_one_calibrator <- function(method, codes, proba) {
  k <- ncol(proba)
  calibrator <- list(method = method, n_classes = k)
  if (method == "none") {
    # identity
  } else if (method == "temperature") {
    calibrator$temperature <- .kogumo_fit_temperature(codes, proba)
  } else if (method == "vector" || method == "dirichlet") {
    fit <- .kogumo_fit_linear_calibrator(
      codes, proba, full = method == "dirichlet")
    calibrator$weights <- fit$weights
    calibrator$bias <- fit$bias
  } else if (method == "platt") {
    if (k != 2L) stop("platt calibration is binary only; ",
                      "use vector or dirichlet for multiclass")
    calibrator$platt <- .kogumo_fit_platt(codes, proba)
  } else if (method == "isotonic") {
    if (k != 2L) stop("isotonic calibration is binary only; ",
                      "use vector or dirichlet for multiclass")
    calibrator$isotonic <- .kogumo_fit_isotonic(codes, proba)
  } else {
    stop("method must be temperature/vector/dirichlet/platt/",
         "isotonic/auto/none, got ", method)
  }
  structure(calibrator, class = "kogumo_calibrator")
}

#' Apply a fitted probability calibrator
#' @param calibrator From `kogumo_fit_calibrator()`.
#' @param proba Probability matrix.
#' @return Calibrated probability matrix.
#' @export
kogumo_calibrate_proba <- function(calibrator, proba) {
  proba <- .kogumo_validate_proba(proba, calibrator$n_classes)
  switch(calibrator$method,
    none = proba,
    temperature = .kogumo_softmax(
      log(pmax(proba, .kogumo_eps)), calibrator$temperature),
    vector = , dirichlet = .kogumo_softmax(
      sweep(log(pmax(proba, .kogumo_eps)) %*% calibrator$weights,
            2L, calibrator$bias, `+`)),
    platt = {
      log_odds <- log(pmax(proba[, 2L], .kogumo_eps) /
                        pmax(proba[, 1L], .kogumo_eps))
      p1 <- stats::plogis(calibrator$platt[["a"]] * log_odds +
                            calibrator$platt[["b"]])
      cbind(1 - p1, p1)
    },
    isotonic = {
      p1 <- stats::approx(calibrator$isotonic$x,
                          calibrator$isotonic$y, xout = proba[, 2L],
                          rule = 2, ties = "ordered")$y
      p1 <- pmin(pmax(p1, 0), 1)
      cbind(1 - p1, p1)
    },
    stop("unknown calibration method ", calibrator$method))
}

.kogumo_stratified_folds <- function(codes, cv, seed) {
  min_count <- min(table(codes))
  n_splits <- min(as.integer(cv), min_count)
  if (n_splits < 2L) {
    stop("need at least 2 rows per class for OOF folds")
  }
  folds <- integer(length(codes))
  .kogumo_with_seed(seed, function() {
    for (cls in unique(codes)) {
      idx <- which(codes == cls)
      folds[idx] <<- sample(rep(seq_len(n_splits),
                                length.out = length(idx)))
    }
  })
  folds
}

#' Fit a probability calibrator on held-out/OOF probabilities
#'
#' `method = "auto"` scores temperature, vector, Dirichlet (and
#' Platt/isotonic when binary) by cross-validated log loss inside
#' the calibration set and refits the winner on all of it.
#' @inheritParams kogumo_log_loss
#' @param method Calibration method or `"auto"`.
#' @param cv Folds for auto selection.
#' @param seed Fold seed.
#' @return Object of class `kogumo_calibrator`.
#' @export
kogumo_fit_calibrator <- function(y, proba, method = "auto", cv = 5,
                                  seed = 0) {
  cp <- .kogumo_codes_proba(y, proba)
  codes <- cp$codes; proba <- cp$proba
  if (method != "auto") {
    return(.kogumo_fit_one_calibrator(method, codes, proba))
  }
  candidates <- c("temperature", "vector", "dirichlet")
  if (ncol(proba) == 2L) candidates <- c(candidates, "platt", "isotonic")
  folds <- .kogumo_stratified_folds(codes, cv, seed)
  scores <- vapply(candidates, function(candidate) {
    losses <- vapply(sort(unique(folds)), function(fold) {
      train <- folds != fold; test <- folds == fold
      cal <- .kogumo_fit_one_calibrator(
        candidate, codes[train], proba[train, , drop = FALSE])
      kogumo_log_loss(codes[test], kogumo_calibrate_proba(
        cal, proba[test, , drop = FALSE]))
    }, numeric(1))
    mean(losses)
  }, numeric(1))
  names(scores) <- candidates
  winner <- candidates[scores <= min(scores) + 1e-4][1L]
  calibrator <- .kogumo_fit_one_calibrator(winner, codes, proba)
  calibrator$scores <- scores
  calibrator
}

# -- conformal prediction sets (APS / RAPS) -----------------------------
# Deterministic scores, coverage conservative by at most one
# calibration row. Marginal coverage at 1 - alpha under
# exchangeability, not conditional on class or regime.

#' APS/RAPS conformity scores
#' @inheritParams kogumo_log_loss
#' @param method `"aps"` or `"raps"`.
#' @param k_reg RAPS regularization start rank.
#' @param lambda RAPS penalty per extra class.
#' @return Numeric score per calibration row.
#' @export
kogumo_conformal_scores <- function(y, proba, method = "aps",
                                    k_reg = 1, lambda = 0.01) {
  cp <- .kogumo_codes_proba(y, proba)
  codes <- cp$codes; proba <- cp$proba
  vapply(seq_along(codes), function(i) {
    order <- order(-proba[i, ])
    rank <- which(order == codes[i])
    score <- sum(proba[i, order[seq_len(rank)]])
    if (method == "raps") {
      score <- score + lambda * max(rank - k_reg, 0)
    } else if (method != "aps") {
      stop("method must be aps or raps, got ", method)
    }
    score
  }, numeric(1))
}

#' Finite-sample conformal quantile
#' @param scores Calibration scores.
#' @param alpha Miscoverage level.
#' @return Quantile threshold.
#' @export
kogumo_conformal_quantile <- function(scores, alpha = 0.1) {
  scores <- sort(scores)
  if (!length(scores)) stop("no calibration scores")
  if (alpha <= 0 || alpha >= 1) stop("alpha must be in (0, 1)")
  level <- min(max(ceiling((length(scores) + 1) * (1 - alpha)), 1),
               length(scores))
  scores[level]
}

#' Conformal prediction sets at a calibrated quantile
#' @param proba Probability matrix.
#' @param quantile From `kogumo_conformal_quantile()`.
#' @inheritParams kogumo_conformal_scores
#' @return Logical matrix, rows are sets, never empty.
#' @export
kogumo_conformal_sets <- function(proba, quantile, method = "aps",
                                  k_reg = 1, lambda = 0.01) {
  proba <- .kogumo_validate_proba(proba)
  sets <- matrix(FALSE, nrow(proba), ncol(proba))
  for (i in seq_len(nrow(proba))) {
    order <- order(-proba[i, ])
    cumulative <- cumsum(proba[i, order])
    if (method == "raps") {
      cumulative <- cumulative +
        lambda * pmax(seq_len(ncol(proba)) - k_reg, 0)
    } else if (method != "aps") {
      stop("method must be aps or raps, got ", method)
    }
    before <- c(0, cumulative[-length(cumulative)])
    include <- before < quantile
    include[1L] <- TRUE
    sets[i, order[include]] <- TRUE
  }
  sets
}

# -- threshold, cost, decision curve ------------------------------------

#' Tune a binary decision threshold on held-out probabilities
#' @inheritParams kogumo_log_loss
#' @param criterion `"youden"`, `"f1"`, or `"cost"`.
#' @param cost_fp,cost_fn Costs for criterion `"cost"`. State them;
#'   they are the decision.
#' @return List with threshold and confusion counts at it.
#' @export
kogumo_threshold_tune <- function(y, proba, criterion = "youden",
                                  cost_fp = 1, cost_fn = 1) {
  cp <- .kogumo_codes_proba(y, proba)
  if (ncol(cp$proba) != 2L) {
    stop("threshold tuning is binary; multiclass uses ",
         "kogumo_expected_cost_predict()")
  }
  codes <- cp$codes; p1 <- cp$proba[, 2L]
  candidates <- sort(unique(c(0, p1, 1)))
  best <- NULL
  for (threshold in candidates) {
    pred <- p1 >= threshold
    tp <- sum(pred & codes == 2L); fp <- sum(pred & codes == 1L)
    fn <- sum(!pred & codes == 2L); tn <- sum(!pred & codes == 1L)
    sensitivity <- if (tp + fn) tp / (tp + fn) else 0
    specificity <- if (tn + fp) tn / (tn + fp) else 0
    precision <- if (tp + fp) tp / (tp + fp) else 0
    f1 <- if (precision + sensitivity) {
      2 * precision * sensitivity / (precision + sensitivity)
    } else 0
    cost <- cost_fp * fp + cost_fn * fn
    score <- switch(criterion,
      youden = sensitivity + specificity - 1,
      f1 = f1,
      cost = -cost,
      stop("criterion must be youden/f1/cost, got ", criterion))
    if (is.null(best) || score > best$score) {
      best <- list(threshold = threshold, criterion = criterion,
                   score = score, tp = tp, fp = fp, fn = fn, tn = tn,
                   sensitivity = sensitivity,
                   specificity = specificity, precision = precision,
                   f1 = f1, cost = cost)
    }
  }
  best
}

#' Decision curve net benefit (binary)
#' @inheritParams kogumo_log_loss
#' @param thresholds Threshold probabilities.
#' @return Data frame with model, treat-all, treat-none net benefit.
#' @export
kogumo_decision_curve <- function(y, proba,
                                  thresholds = seq(0.01, 0.99, by = 0.01)) {
  cp <- .kogumo_codes_proba(y, proba)
  if (ncol(cp$proba) != 2L) stop("decision curve is binary")
  codes <- cp$codes; n <- length(codes)
  prevalence <- mean(codes == 2L)
  do.call(rbind, lapply(thresholds, function(pt) {
    pred <- cp$proba[, 2L] >= pt
    tp <- sum(pred & codes == 2L) / n
    fp <- sum(pred & codes == 1L) / n
    odds <- pt / (1 - pt)
    data.frame(threshold = pt, net_benefit = tp - fp * odds,
               treat_all = prevalence - (1 - prevalence) * odds,
               treat_none = 0)
  }))
}

#' Argmin expected-cost decisions
#' @param proba Probability matrix.
#' @param cost_matrix `cost_matrix[i, j]` = cost of predicting j
#'   when truth is i.
#' @return Integer class codes.
#' @export
kogumo_expected_cost_predict <- function(proba, cost_matrix) {
  proba <- .kogumo_validate_proba(proba)
  cost_matrix <- as.matrix(cost_matrix)
  if (!identical(dim(cost_matrix), c(ncol(proba), ncol(proba)))) {
    stop("cost_matrix must be ", ncol(proba), "x", ncol(proba))
  }
  max.col(-(proba %*% cost_matrix), ties.method = "first")
}

# -- class imbalance ------------------------------------------------------

#' Per-class weights
#' @param y Labels or codes.
#' @param mode `"balanced"`, `"sqrt"`, or `"none"`.
#' @return Numeric weight per class.
#' @export
kogumo_class_weights <- function(y, mode = "balanced") {
  encoded <- kogumo_encode_labels(y)
  counts <- tabulate(encoded$codes, nbins = length(encoded$classes))
  if (any(counts == 0L)) stop("every class needs at least one row")
  k <- length(counts); n <- length(encoded$codes)
  switch(mode,
    balanced = n / (k * counts),
    sqrt = sqrt(n / (k * counts)),
    none = rep(1, k),
    stop("mode must be balanced/sqrt/none, got ", mode))
}

#' Prior correction of probabilities
#' @param proba Probability matrix.
#' @param source_prior Class mix probabilities came from.
#' @param target_prior Deployment class mix.
#' @return Adjusted probability matrix.
#' @export
kogumo_prior_correction <- function(proba, source_prior, target_prior) {
  proba <- .kogumo_validate_proba(proba)
  if (length(source_prior) != ncol(proba) ||
      length(target_prior) != ncol(proba)) {
    stop("priors must match the number of classes")
  }
  if (any(source_prior <= 0) || any(target_prior < 0) ||
      sum(target_prior) <= 0) {
    stop("source prior must be positive, target nonnegative")
  }
  adjusted <- sweep(proba, 2L, target_prior / source_prior, `*`)
  adjusted / rowSums(adjusted)
}

#' Class-balanced context indices
#' @param y Labels or codes.
#' @param max_rows Optional context cap.
#' @param seed Sampling seed.
#' @return Shuffled integer indices, equal rows per class.
#' @export
kogumo_balanced_context <- function(y, max_rows = NULL, seed = 0) {
  encoded <- kogumo_encode_labels(y)
  codes <- encoded$codes
  per_class <- split(seq_along(codes), codes)
  cap <- min(lengths(per_class))
  if (!is.null(max_rows)) {
    cap <- min(cap, max(1L, as.integer(max_rows) %/%
                            length(per_class)))
  }
  .kogumo_with_seed(seed, function() {
    picked <- unlist(lapply(per_class, function(idx) {
      sample(idx, size = cap, replace = FALSE)
    }))
    sample(picked)
  })
}

# -- backends and the classifier fit -------------------------------------
# Backend contract: function(x_context, codes, x_query) returning an
# [n_query, K] probability matrix, codes 1..K, columns in class
# order. The checkpoint backend runs the R torch classifier model
# with the feature recipe and cyclic category shifts per estimator,
# mirroring the Python recipe (AverageEstimators then Softmax).

#' Stub classification backend (centroid softmax)
#'
#' Deterministic stand-in for tests, examples, and wiring the
#' helper surface without a checkpoint download. Not a foundation
#' model; do not report its numbers as
#' kogumo performance.
#' @param temperature Softmax temperature.
#' @return A backend function.
#' @export
kogumo_stub_backend <- function(temperature = 1) {
  force(temperature)
  function(x_context, codes, x_query) {
    x_context <- as.matrix(x_context)
    x_query <- as.matrix(x_query)
    k <- max(codes)
    center <- colMeans(x_context, na.rm = TRUE)
    scale <- apply(x_context, 2L, stats::sd, na.rm = TRUE)
    scale[!is.finite(scale) | scale == 0] <- 1
    fill <- function(x) {
      for (j in seq_len(ncol(x))) {
        x[!is.finite(x[, j]), j] <- center[j]
      }
      sweep(sweep(x, 2L, center, `-`), 2L, scale, `/`)
    }
    ctx <- fill(x_context)
    qry <- fill(x_query)
    centroids <- matrix(0, k, ncol(x_context))
    for (cls in seq_len(k)) {
      rows <- ctx[codes == cls, , drop = FALSE]
      if (nrow(rows)) centroids[cls, ] <- colMeans(rows)
    }
    dist <- vapply(seq_len(k), function(cls) {
      rowSums(sweep(qry, 2L, centroids[cls, ], `-`)^2)
    }, numeric(nrow(qry)))
    if (is.null(dim(dist))) dist <- matrix(dist, nrow = nrow(qry))
    .kogumo_softmax(-dist / max(ncol(x_context), 1L), temperature)
  }
}

.kogumo_checkpoint_backend <- function(tier, weights_path,
                                       num_estimators, seed) {
  model <- kogumo_classifier_model(tier)
  state <- .kogumo_load_weights(tier, weights_path,
                                task = "classification")
  .kogumo_load_state(model, state)
  force(model); force(num_estimators); force(seed)
  function(x_context, codes, x_query) {
    if (!is.null(seed)) set.seed(seed)
    k <- max(codes)
    recipe <- .kogumo_recipe_fit(x_context, as.numeric(codes),
                                 num_estimators)
    shifts <- sample.int(k, num_estimators, replace = TRUE) - 1L
    logits_sum <- matrix(0, nrow(x_query), k)
    torch::with_no_grad({
      for (e in seq_len(num_estimators)) {
        x_ctx <- .kogumo_recipe_transform(recipe, x_context, e)
        x_q <- .kogumo_recipe_transform(recipe, x_query, e)
        shifted <- (codes - 1L + shifts[e]) %% k + 1L
        y_tensor <- torch::torch_tensor(
          matrix(shifted, nrow = 1L), dtype = torch::torch_long())
        pieces <- list()
        for (start in seq(1L, nrow(x_q), by = 512L)) {
          end <- min(start + 511L, nrow(x_q))
          x_all <- rbind(x_ctx, x_q[start:end, , drop = FALSE])
          x_tensor <- torch::torch_tensor(
            x_all, dtype = torch::torch_float())$unsqueeze(1L)
          out <- model(x_tensor, y_tensor)
          pieces[[length(pieces) + 1L]] <-
            as.matrix(out[1L, , ]$cpu())[, seq_len(k), drop = FALSE]
        }
        logits <- do.call(rbind, pieces)
        # Unshift columns back to original class order.
        unshifted <- matrix(0, nrow(logits), k)
        for (cls in seq_len(k)) {
          unshifted[, cls] <-
            logits[, (cls - 1L + shifts[e]) %% k + 1L]
        }
        logits_sum <- logits_sum + unshifted
        gc(verbose = FALSE)
      }
    })
    .kogumo_softmax(logits_sum / num_estimators)
  }
}

#' Fit a kogumo classifier on context data
#'
#' No parameters are trained: labeled rows become context for
#' in-context prediction. `kogumo_classifier_use()` is the exact
#' alias with the honest verb. At most 10 classes; binary is K = 2.
#' Nano classification weights download by default from
#' `Nanite-Labs/nanites-kogumo-nano-tabular-classification` (pinned
#' revision, cached). Atto is in training: pass `weights_path`
#' (local safetensors) or `backend` (a function
#' `function(x_context, codes, x_query)` returning probabilities;
#' `kogumo_stub_backend()` for wiring and tests).
#'
#' @param x Numeric matrix or data frame of features.
#' @param y Labels, 2 to 10 classes.
#' @param tier `"nano"` or `"atto"`.
#' @param backend Backend function or NULL.
#' @param weights_path Local classification safetensors file.
#'   Overrides the nano download; required for atto.
#' @param num_estimators Recipe estimators (checkpoint backend).
#' @param context_size Context row cap; most recent rows kept, or
#'   class-balanced with `balanced_context = TRUE`.
#' @param threshold Binary decision threshold on the probability of
#'   the second class in `classes` order.
#' @param cost_matrix Optional K x K decision costs.
#' @param class_weight `"balanced"`, `"sqrt"`, or NULL; reweights
#'   predicted probabilities by prior correction.
#' @param balanced_context Subsample context class-balanced.
#' @param seed Recipe seed.
#' @return Object of class `kogumo_classifier_fit`.
#' @export
kogumo_classifier_fit <- function(x, y, tier = "nano", backend = NULL,
                                  weights_path = NULL,
                                  num_estimators = 8L,
                                  context_size = NULL,
                                  threshold = 0.5,
                                  cost_matrix = NULL,
                                  class_weight = NULL,
                                  balanced_context = FALSE,
                                  seed = NULL) {
  if (!tier %in% c("nano", "atto") && is.null(backend) &&
      is.null(weights_path)) {
    stop("classification tiers are c(\"nano\", \"atto\"), got '",
         tier, "'")
  }
  x <- as.matrix(x)
  if (!is.numeric(x)) stop("features must be numeric")
  encoded <- kogumo_encode_labels(y)
  codes <- encoded$codes
  classes <- encoded$classes
  if (nrow(x) != length(codes)) stop("x and y length mismatch")
  if (length(unique(codes)) < 2L) {
    stop("fit needs at least 2 classes present")
  }
  cap <- if (is.null(context_size)) 4096L else as.integer(context_size)
  if (nrow(x) > cap) {
    idx <- if (balanced_context) {
      sort(kogumo_balanced_context(codes, max_rows = cap,
                                   seed = if (is.null(seed)) 0 else seed))
    } else {
      seq.int(nrow(x) - cap + 1L, nrow(x))
    }
    missing <- setdiff(seq_along(classes), unique(codes[idx]))
    if (length(missing)) {
      extra <- vapply(missing, function(k) max(which(codes == k)),
                      integer(1))
      idx <- sort(c(idx, extra))
    }
    x <- x[idx, , drop = FALSE]
    codes <- codes[idx]
  }
  if (is.null(backend)) {
    cfg <- kogumo_config(tier)
    if (is.null(weights_path) && !cfg$classification_published) {
      planned <- cfg$hf_classification_repo
      if (is.na(planned)) planned <- "nano/atto"
      stop("no published classification checkpoint for '", tier,
           "' yet (atto is in training; planned repo ", planned,
           " is a placeholder, not downloadable): pass ",
           "weights_path = <local safetensors> or ",
           "backend = <function> ",
           "(kogumo_stub_backend() for wiring/tests), or use ",
           "tier = \"nano\" for the published checkpoint")
    }
    backend <- .kogumo_checkpoint_backend(
      tier, weights_path, num_estimators, seed)
  }
  fit <- structure(
    list(tier = tier, backend = backend, x_context = x,
         codes_context = codes, classes = classes,
         feature_names = colnames(x), threshold = threshold,
         cost_matrix = cost_matrix, class_weight = class_weight,
         class_prior = tabulate(codes, length(classes)) / length(codes),
         num_estimators = num_estimators),
    class = "kogumo_classifier_fit")
  fit$refit <- function(x_new, y_new) {
    kogumo_classifier_fit(
      x_new, y_new, tier = tier, backend = backend,
      num_estimators = num_estimators, context_size = context_size,
      threshold = threshold, cost_matrix = cost_matrix,
      class_weight = class_weight,
      balanced_context = balanced_context, seed = seed)
  }
  fit
}

#' @rdname kogumo_classifier_fit
#' @export
kogumo_classifier_use <- kogumo_classifier_fit

.kogumo_proba <- function(object, new_data) {
  UseMethod(".kogumo_proba")
}

.kogumo_proba.kogumo_classifier_fit <- function(object, new_data) {
  x <- as.matrix(new_data)
  if (!is.null(object$feature_names) && !is.null(colnames(x))) {
    x <- x[, object$feature_names, drop = FALSE]
  }
  if (ncol(x) != ncol(object$x_context)) {
    stop("new_data has ", ncol(x), " features, fit saw ",
         ncol(object$x_context))
  }
  proba <- .kogumo_validate_proba(
    object$backend(object$x_context, object$codes_context, x),
    length(object$classes))
  if (!is.null(object$class_weight)) {
    weights <- kogumo_class_weights(object$codes_context,
                                    mode = object$class_weight)
    proba <- kogumo_prior_correction(
      proba, object$class_prior, object$class_prior * weights)
  }
  colnames(proba) <- as.character(object$classes)
  proba
}

.kogumo_decide <- function(object, proba) {
  if (!is.null(object$cost_matrix)) {
    codes <- kogumo_expected_cost_predict(proba, object$cost_matrix)
  } else if (ncol(proba) == 2L) {
    codes <- as.integer(proba[, 2L] >=
                          if (is.null(object$threshold)) 0.5
                          else object$threshold) + 1L
  } else {
    codes <- max.col(proba, ties.method = "first")
  }
  object$classes[codes]
}

#' Predict with a fitted kogumo classifier
#' @param object A classifier fit or wrapper object.
#' @param new_data Numeric matrix or data frame.
#' @param type `"prob"` probability matrix, `"class"` labels.
#' @param ... Unused.
#' @return Probability matrix or label vector.
#' @export
predict.kogumo_classifier_fit <- function(
    object, new_data, type = c("prob", "class"), ...) {
  type <- match.arg(type)
  proba <- .kogumo_proba(object, new_data)
  if (type == "prob") proba else .kogumo_decide(object, proba)
}

#' Top-k predicted labels and probabilities
#' @inheritParams predict.kogumo_classifier_fit
#' @param k Number of labels per row.
#' @return List with `labels` and `probabilities` matrices.
#' @export
kogumo_predict_topk <- function(object, new_data, k = 3) {
  proba <- .kogumo_proba(object, new_data)
  k <- min(as.integer(k), ncol(proba))
  order <- t(apply(-proba, 1L, order))[, seq_len(k), drop = FALSE]
  labels <- matrix(object$classes[order], nrow = nrow(proba))
  probabilities <- matrix(
    proba[cbind(rep(seq_len(nrow(proba)), k), as.vector(order))],
    nrow = nrow(proba))
  list(labels = labels, probabilities = probabilities)
}

#' @export
print.kogumo_classifier_fit <- function(x, ...) {
  cat(sprintf("kogumo classifier %s: %d context rows, %d classes (%s)\n",
              x$tier, nrow(x$x_context), length(x$classes),
              paste(x$classes, collapse = ", ")))
  invisible(x)
}

.kogumo_oof_proba <- function(refit, x, codes, cv, seed) {
  x <- as.matrix(x)
  k <- max(codes)
  folds <- .kogumo_stratified_folds(codes, cv, seed)
  oof <- matrix(0, length(codes), k)
  for (fold in sort(unique(folds))) {
    train <- folds != fold
    test <- folds == fold
    fit <- refit(x[train, , drop = FALSE], codes[train])
    proba <- .kogumo_proba(fit, x[test, , drop = FALSE])
    for (j in seq_along(fit$classes)) {
      oof[test, fit$classes[j]] <- proba[, j]
    }
  }
  .kogumo_validate_proba(oof, k)
}

.kogumo_wrapper_fit <- function(object, x, codes, extra, class) {
  structure(c(list(classes = object$classes,
                   threshold = object$threshold,
                   cost_matrix = object$cost_matrix,
                   base = object), extra),
            class = c(class, "kogumo_classifier_wrapper"))
}

#' @export
predict.kogumo_classifier_wrapper <- function(
    object, new_data, type = c("prob", "class"), ...) {
  type <- match.arg(type)
  proba <- .kogumo_proba(object, new_data)
  if (type == "prob") proba else .kogumo_decide(object, proba)
}

#' Calibrate a fitted classifier on out-of-fold probabilities
#'
#' The calibrator is fit on OOF probabilities from refits of the
#' base classifier; calibrated OOF metrics use per-fold
#' calibrators, so they are not scored on their own fit rows.
#' @param object A `kogumo_classifier_fit`.
#' @param x,y Training features and labels (for OOF refits).
#' @param method Calibration method or `"auto"`.
#' @param cv OOF folds.
#' @param seed Fold seed.
#' @return Wrapper object; predict type `"prob"`/`"class"`.
#' @export
kogumo_calibrate_classifier <- function(object, x, y, method = "auto",
                                        cv = 5, seed = 0) {
  codes <- kogumo_encode_labels(y, classes = object$classes)$codes
  oof <- .kogumo_oof_proba(object$refit, x, codes, cv, seed)
  calibrator <- kogumo_fit_calibrator(codes, oof, method = method,
                                      cv = cv, seed = seed)
  folds <- .kogumo_stratified_folds(codes, cv, seed)
  calibrated_oof <- matrix(0, nrow(oof), ncol(oof))
  for (fold in sort(unique(folds))) {
    train <- folds != fold; test <- folds == fold
    fold_cal <- kogumo_fit_calibrator(
      codes[train], oof[train, , drop = FALSE],
      method = calibrator$method, seed = seed)
    calibrated_oof[test, ] <- kogumo_calibrate_proba(
      fold_cal, oof[test, , drop = FALSE])
  }
  .kogumo_wrapper_fit(object, x, codes, list(
    calibrator = calibrator, oof_proba = oof,
    calibrated_oof_proba = calibrated_oof,
    oof_metrics = list(
      raw = kogumo_classification_metrics(codes, oof),
      calibrated = kogumo_classification_metrics(
        codes, calibrated_oof))),
    "kogumo_calibrated_classifier")
}

.kogumo_proba.kogumo_calibrated_classifier <- function(object, new_data) {
  kogumo_calibrate_proba(object$calibrator,
                         .kogumo_proba(object$base, new_data))
}

.kogumo_fit_correctors <- function(x, codes, base_proba, residual,
                                   max_iter, learning_rate,
                                   max_leaf_nodes, class_weight,
                                   seed, refit) {
  k <- ncol(base_proba)
  log_p <- log(pmax(base_proba, .kogumo_eps))
  weights <- NULL
  if (!is.null(class_weight)) {
    per_class <- kogumo_class_weights(codes, mode = class_weight)
    weights <- per_class[codes]
  }
  if (residual == "self") {
    return(list(list(cls = "self", fit = refit(x, codes))))
  }
  if (residual != "hgb") {
    stop("residual must be hgb or self, got ", residual)
  }
  classes_to_fit <- if (k == 2L) 2L else seq_len(k)
  lapply(classes_to_fit, function(cls) {
    offset <- if (k == 2L) {
      log_p[, 2L] - log_p[, 1L]
    } else {
      log_p[, cls]
    }
    fit <- kogumo_hgb_classifier(
      x, as.integer(codes == cls) + 1L, max_iter = max_iter,
      learning_rate = learning_rate,
      max_leaf_nodes = max_leaf_nodes, seed = seed,
      sample_weight = weights, init_offset = offset)
    list(cls = cls, fit = fit)
  })
}

.kogumo_correction <- function(correctors, x, base_proba) {
  k <- ncol(base_proba)
  log_p <- log(pmax(base_proba, .kogumo_eps))
  delta <- matrix(0, nrow(base_proba), k)
  for (corrector in correctors) {
    if (identical(corrector$cls, "self")) {
      self_p <- .kogumo_proba(corrector$fit, x)
      delta <- log(pmax(self_p, .kogumo_eps)) - log_p
    } else if (k == 2L) {
      score <- predict(corrector$fit, new_data = x, type = "score")
      delta[, 2L] <- score
      delta[, 1L] <- -score
    } else {
      delta[, corrector$cls] <- predict(
        corrector$fit, new_data = x, type = "score")
    }
  }
  delta
}

#' Gated log-odds residual boosting for a classifier
#'
#' Binary: one logistic hgb.cpp booster corrects the base
#' log-odds. Multiclass: one booster per class, one-vs-rest,
#' renormalized by softmax; stated plainly, not a joint softmax
#' booster. The gate is cross-fitted OOF log loss: correctors are
#' cross-fit so gate and shrinkage are not scored on memorized
#' rows, and if no shrinkage beats the base, prediction is the
#' base alone. `residual = "self"` boosts with a refit of the base
#' classifier instead of trees.
#' @inheritParams kogumo_calibrate_classifier
#' @param residual `"hgb"` or `"self"`.
#' @param shrinkage `"auto"` grid on OOF log loss, or a number.
#' @param max_iter,learning_rate,max_leaf_nodes Booster defaults,
#'   mirroring Python.
#' @param class_weight Optional class weighting for correctors.
#' @return Wrapper object with `gate` and `shrinkage`.
#' @export
kogumo_boost_classifier <- function(object, x, y, residual = "hgb",
                                    cv = 5, shrinkage = "auto",
                                    max_iter = 200,
                                    learning_rate = 0.06,
                                    max_leaf_nodes = 31,
                                    class_weight = NULL, seed = 0) {
  x <- as.matrix(x)
  codes <- kogumo_encode_labels(y, classes = object$classes)$codes
  oof <- .kogumo_oof_proba(object$refit, x, codes, cv, seed)
  folds <- .kogumo_stratified_folds(codes, cv, seed)
  delta <- matrix(0, nrow(oof), ncol(oof))
  for (fold in sort(unique(folds))) {
    train <- folds != fold; test <- folds == fold
    fold_correctors <- .kogumo_fit_correctors(
      x[train, , drop = FALSE], codes[train],
      oof[train, , drop = FALSE], residual, max_iter,
      learning_rate, max_leaf_nodes, class_weight, seed,
      object$refit)
    delta[test, ] <- .kogumo_correction(
      fold_correctors, x[test, , drop = FALSE],
      oof[test, , drop = FALSE])
  }
  log_p <- log(pmax(oof, .kogumo_eps))
  base_loss <- kogumo_log_loss(codes, oof)
  grid <- if (identical(shrinkage, "auto")) {
    c(0, seq(0.05, 1, length.out = 20))
  } else {
    c(0, as.numeric(shrinkage))
  }
  losses <- vapply(grid, function(s) {
    kogumo_log_loss(codes, .kogumo_softmax(log_p + s * delta))
  }, numeric(1))
  best <- which.min(losses)
  chosen <- grid[best]
  gate <- list(
    boost = chosen > 0 && losses[best] < base_loss,
    base_oof_log_loss = base_loss,
    boosted_oof_log_loss = losses[best],
    shrinkage = chosen,
    reason = if (chosen > 0 && losses[best] < base_loss) {
      "OOF log loss improves"
    } else {
      "no shrinkage beats base OOF log loss; refusing"
    })
  if (!gate$boost) chosen <- 0
  correctors <- .kogumo_fit_correctors(
    x, codes, oof, residual, max_iter, learning_rate,
    max_leaf_nodes, class_weight, seed, object$refit)
  .kogumo_wrapper_fit(object, x, codes, list(
    correctors = correctors, shrinkage = chosen, gate = gate,
    oof_proba = oof), "kogumo_boosted_classifier")
}

.kogumo_proba.kogumo_boosted_classifier <- function(object, new_data) {
  base_proba <- .kogumo_proba(object$base, new_data)
  if (object$shrinkage == 0) return(base_proba)
  delta <- .kogumo_correction(object$correctors, as.matrix(new_data),
                              base_proba)
  .kogumo_softmax(log(pmax(base_proba, .kogumo_eps)) +
                    object$shrinkage * delta)
}

#' Caruana greedy ensemble selection for classifiers
#'
#' Candidates are fitted classifier objects with refit closures;
#' selection greedily adds the candidate whose inclusion most
#' improves OOF log loss (or macro OvR AUC). Weights are pick
#' shares.
#' @param fits Named list of `kogumo_classifier_fit` objects.
#' @param x,y Training features and labels.
#' @param cv OOF folds.
#' @param max_picks Maximum greedy picks with replacement.
#' @param tol Stop when score improvement falls below this.
#' @param metric `"logloss"` or `"auc"`.
#' @param seed Fold seed.
#' @return Wrapper object with `weights`, `counts`, `picks`.
#' @export
kogumo_ensemble_classifier <- function(fits, x, y, cv = 5,
                                       max_picks = 30, tol = 1e-4,
                                       metric = "logloss", seed = 0) {
  if (!length(fits)) stop("fits must be non-empty")
  if (is.null(names(fits))) {
    names(fits) <- paste0("cand_", seq_along(fits))
  }
  classes <- fits[[1L]]$classes
  codes <- kogumo_encode_labels(y, classes = classes)$codes
  oofs <- lapply(fits, function(fit) {
    .kogumo_oof_proba(fit$refit, x, codes, cv, seed)
  })
  score <- function(proba) {
    if (metric == "logloss") {
      -kogumo_log_loss(codes, proba)
    } else if (metric == "auc") {
      kogumo_auc_ovr(codes, proba)
    } else {
      stop("metric must be logloss or auc, got ", metric)
    }
  }
  counts <- integer(length(fits)); names(counts) <- names(fits)
  picks <- character(0)
  current <- matrix(0, length(codes), length(classes))
  current_score <- -Inf
  for (step in seq_len(max_picks)) {
    scores <- vapply(oofs, function(oof) {
      score((current * (step - 1) + oof) / step)
    }, numeric(1))
    best <- which.max(scores)
    if (step > 1L && scores[best] <= current_score + tol) break
    counts[best] <- counts[best] + 1L
    picks <- c(picks, names(fits)[best])
    current <- (current * (step - 1) + oofs[[best]]) / step
    current_score <- scores[best]
  }
  weights <- counts / sum(counts)
  structure(
    list(classes = classes, threshold = fits[[1L]]$threshold,
         cost_matrix = fits[[1L]]$cost_matrix,
         fits = fits[counts > 0], weights = weights,
         counts = counts, picks = picks, oof_score = current_score,
         oof_proba = oofs),
    class = c("kogumo_ensemble_classifier",
              "kogumo_classifier_wrapper"))
}

.kogumo_proba.kogumo_ensemble_classifier <- function(object, new_data) {
  proba <- NULL
  for (name in names(object$fits)) {
    contribution <- object$weights[[name]] *
      .kogumo_proba(object$fits[[name]], new_data)
    proba <- if (is.null(proba)) contribution else proba + contribution
  }
  .kogumo_validate_proba(proba, length(object$classes))
}

#' Conformal prediction sets around a classifier (APS/RAPS)
#' @inheritParams kogumo_calibrate_classifier
#' @param alpha Miscoverage level.
#' @param method `"raps"` or `"aps"`.
#' @param k_reg,lambda RAPS regularization.
#' @return Wrapper object; `kogumo_predict_sets()` for sets.
#' @export
kogumo_conformal_classifier <- function(object, x, y, alpha = 0.1,
                                        method = "raps", k_reg = 1,
                                        lambda = 0.01, cv = 5,
                                        seed = 0) {
  codes <- kogumo_encode_labels(y, classes = object$classes)$codes
  oof <- .kogumo_oof_proba(object$refit, x, codes, cv, seed)
  scores <- kogumo_conformal_scores(codes, oof, method = method,
                                    k_reg = k_reg, lambda = lambda)
  quantile <- kogumo_conformal_quantile(scores, alpha = alpha)
  cal_sets <- kogumo_conformal_sets(oof, quantile, method = method,
                                    k_reg = k_reg, lambda = lambda)
  .kogumo_wrapper_fit(object, x, codes, list(
    alpha = alpha, method = method, k_reg = k_reg, lambda = lambda,
    quantile = quantile, oof_proba = oof,
    calibration_coverage = mean(
      cal_sets[cbind(seq_along(codes), codes)]),
    calibration_set_size = mean(rowSums(cal_sets))),
    "kogumo_conformal_classifier")
}

.kogumo_proba.kogumo_conformal_classifier <- function(object, new_data) {
  .kogumo_proba(object$base, new_data)
}

#' Prediction sets from a conformal classifier
#' @param object From `kogumo_conformal_classifier()`.
#' @param new_data Numeric matrix or data frame.
#' @return Logical matrix, or list of label vectors with
#'   `labels = TRUE`.
#' @param labels Return label lists instead of logical matrix.
#' @export
kogumo_predict_sets <- function(object, new_data, labels = FALSE) {
  sets <- kogumo_conformal_sets(
    .kogumo_proba(object, new_data), object$quantile,
    method = object$method, k_reg = object$k_reg,
    lambda = object$lambda)
  colnames(sets) <- as.character(object$classes)
  if (!labels) return(sets)
  lapply(seq_len(nrow(sets)), function(i) object$classes[sets[i, ]])
}

# -- explainability ---------------------------------------------------------

#' Permutation importance by log-loss increase
#' @param object Fitted classifier or wrapper.
#' @param x,y Evaluation features and labels.
#' @param n_repeats Permutations per feature.
#' @param seed Permutation seed.
#' @return Data frame sorted by importance. Importance is not causal.
#' @export
kogumo_importance_classifier <- function(object, x, y, n_repeats = 5,
                                         seed = 0) {
  x <- as.matrix(x)
  codes <- kogumo_encode_labels(y, classes = object$classes)$codes
  base <- kogumo_log_loss(codes, .kogumo_proba(object, x))
  feature_names <- colnames(x)
  if (is.null(feature_names)) {
    feature_names <- paste0("x", seq_len(ncol(x)) - 1L)
  }
  rows <- .kogumo_with_seed(seed, function() {
    lapply(seq_len(ncol(x)), function(j) {
      increases <- vapply(seq_len(n_repeats), function(rep) {
        shuffled <- x
        shuffled[, j] <- sample(shuffled[, j])
        kogumo_log_loss(codes, .kogumo_proba(object, shuffled)) - base
      }, numeric(1))
      data.frame(feature = feature_names[j],
                 log_loss_increase = mean(increases),
                 log_loss_increase_std = stats::sd(increases),
                 base_log_loss = base, stringsAsFactors = FALSE)
    })
  })
  out <- do.call(rbind, rows)
  out <- out[order(-out$log_loss_increase), ]
  rownames(out) <- NULL
  out
}

#' Partial dependence of class probabilities
#' @inheritParams kogumo_importance_classifier
#' @param x Numeric matrix or data frame of query features.
#' @param feature Column name or index.
#' @param grid_size Grid points between 2% and 98% quantiles.
#' @return Long data frame: feature, value, class, mean_probability.
#' @export
kogumo_pdp_classifier <- function(object, x, feature, grid_size = 20) {
  x <- as.matrix(x)
  feature_names <- colnames(x)
  if (is.null(feature_names)) {
    feature_names <- paste0("x", seq_len(ncol(x)) - 1L)
  }
  j <- if (is.character(feature)) {
    match(feature, feature_names)
  } else {
    as.integer(feature)
  }
  if (is.na(j)) stop("feature not found: ", feature)
  values <- x[is.finite(x[, j]), j]
  grid <- unique(stats::quantile(
    values, seq(0.02, 0.98, length.out = grid_size), names = FALSE))
  rows <- list()
  for (value in grid) {
    modified <- x
    modified[, j] <- value
    proba <- .kogumo_proba(object, modified)
    for (k in seq_len(ncol(proba))) {
      rows[[length(rows) + 1L]] <- data.frame(
        feature = feature_names[j], value = value,
        class = object$classes[k],
        mean_probability = mean(proba[, k]),
        stringsAsFactors = FALSE)
    }
  }
  do.call(rbind, rows)
}

# -- fine-tuning, distillation, stage-3 diet (cross-entropy) -------------
# Operate on a kogumo_classifier_model() nn_module (local checkpoint
# weights, random-init for wiring tests) through the feature recipe
# with one estimator. Selection is held-out log loss, never accuracy.

.kogumo_cls_forward <- function(model, x_context, codes_context,
                                x_query, n_classes) {
  recipe <- .kogumo_recipe_fit(x_context, as.numeric(codes_context), 1L)
  x_ctx <- .kogumo_recipe_transform(recipe, x_context, 1L)
  x_q <- .kogumo_recipe_transform(recipe, x_query, 1L)
  x_all <- rbind(x_ctx, x_q)
  x_tensor <- torch::torch_tensor(
    x_all, dtype = torch::torch_float())$unsqueeze(1L)
  y_tensor <- torch::torch_tensor(
    matrix(as.integer(codes_context), nrow = 1L),
    dtype = torch::torch_long())
  out <- model(x_tensor, y_tensor)
  # Last ICL layer queries only query rows: out rows are queries.
  logits <- out[1L, , seq_len(n_classes)]
  torch::nnf_softmax(logits, dim = -1L)
}

.kogumo_cls_episode_indices <- function(codes, context_size,
                                        query_size) {
  classes <- sort(unique(codes))
  per_class <- max(1L, as.integer(context_size) %/% length(classes))
  context <- unlist(lapply(classes, function(cls) {
    idx <- which(codes == cls)
    sample(idx, size = min(per_class, length(idx)))
  }))
  remaining <- setdiff(seq_along(codes), context)
  if (length(context) < context_size && length(remaining)) {
    extra <- sample(remaining, size = min(
      context_size - length(context), length(remaining)))
    context <- c(context, extra)
    remaining <- setdiff(seq_along(codes), context)
  }
  query <- if (length(remaining) >= query_size) {
    sample(remaining, size = query_size)
  } else {
    sample(seq_along(codes), size = query_size, replace = TRUE)
  }
  list(context = sample(context), query = query)
}

.kogumo_cls_trainable <- function(model, freeze) {
  names_all <- names(model$named_parameters())
  switch(freeze,
    none = names_all,
    head = grep("^icl_block\\.(head|y_lin)\\.", names_all,
                value = TRUE),
    icl = grep("^icl_block\\.", names_all, value = TRUE),
    stop("freeze must be none/head/icl, got ", freeze))
}

#' Fine-tune a classification checkpoint on one labeled table
#'
#' Cross-entropy loss, held-out log-loss checkpoint selection
#' (best weights restored), optional class weights, optional
#' teacher distillation with temperature-scaled KL. `teacher` is a
#' classifier nn_module or a function `function(x) proba`. Dose
#' guidance transfers from regression only as a starting point:
#' lr 1e-5 single-table, validate on held-out log loss.
#' @param model From `kogumo_classifier_model()`.
#' @param x,y Features and labels.
#' @param epochs,iters_per_epoch Training loop size.
#' @param lr AdamW learning rate.
#' @param context_size,query_size Episode sizes.
#' @param val_frac Held-out fraction, stratified.
#' @param freeze `"none"`, `"head"`, or `"icl"`.
#' @param class_weight `"balanced"`, `"sqrt"`, or NULL.
#' @param teacher Teacher module or probability function.
#' @param distill_alpha,temperature Distillation weight/temperature.
#' @param seed Seed.
#' @param weight_decay AdamW weight decay.
#' @return List with `model` and `history`.
#' @export
kogumo_finetune_classifier <- function(
    model, x, y, epochs = 25, iters_per_epoch = 10, lr = 1e-5,
    context_size = 512, query_size = 128, val_frac = 0.2,
    freeze = "none", class_weight = NULL, teacher = NULL,
    distill_alpha = 1.0, temperature = 2.0, seed = 0,
    weight_decay = 0) {
  x <- as.matrix(x)
  encoded <- kogumo_encode_labels(y)
  codes <- encoded$codes
  k <- length(encoded$classes)
  set.seed(seed)
  torch::torch_manual_seed(seed)
  val_idx <- unlist(lapply(sort(unique(codes)), function(cls) {
    idx <- sample(which(codes == cls))
    n_val <- max(1L, as.integer(round(val_frac * length(idx))))
    if (length(idx) - n_val < 2L) n_val <- max(0L, length(idx) - 2L)
    idx[seq_len(n_val)]
  }))
  train_idx <- setdiff(seq_along(codes), val_idx)
  if (!length(val_idx) || length(train_idx) < 4L) {
    stop("not enough rows per class for a val split")
  }
  weights <- NULL
  if (!is.null(class_weight)) {
    weights <- torch::torch_tensor(
      kogumo_class_weights(codes, mode = class_weight),
      dtype = torch::torch_float())
  }
  trainable <- .kogumo_cls_trainable(model, freeze)
  .kogumo_set_requires_grad(model, trainable)
  optimizer <- torch::optim_adamw(
    unname(model$named_parameters()[trainable]),
    lr = lr, weight_decay = weight_decay)
  evaluate <- function() {
    model$eval()
    set.seed(seed + 999983L)
    episode <- .kogumo_cls_episode_indices(
      codes[train_idx], min(context_size, length(train_idx)), 1L)
    ctx <- train_idx[episode$context]
    proba <- torch::with_no_grad(as.matrix(
      .kogumo_cls_forward(model, x[ctx, , drop = FALSE], codes[ctx],
                          x[val_idx, , drop = FALSE], k)$cpu()))
    kogumo_log_loss(codes[val_idx], proba)
  }
  history <- list(val_log_loss = evaluate())
  best <- history$val_log_loss[1L]
  best_state <- .kogumo_snapshot_state(model)
  for (epoch in seq_len(epochs)) {
    model$train()
    for (iter in seq_len(iters_per_epoch)) {
      episode <- .kogumo_cls_episode_indices(
        codes[train_idx], min(context_size, length(train_idx)),
        min(query_size, length(train_idx)))
      ctx <- train_idx[episode$context]
      qry <- train_idx[episode$query]
      proba <- .kogumo_cls_forward(
        model, x[ctx, , drop = FALSE], codes[ctx],
        x[qry, , drop = FALSE], k)
      log_p <- torch::torch_log(proba$clamp(min = .kogumo_eps))
      loss <- torch::nnf_nll_loss(
        log_p, torch::torch_tensor(codes[qry],
                                   dtype = torch::torch_long()),
        weight = weights)
      if (!is.null(teacher)) {
        teacher_p <- if (is.function(teacher)) {
          .kogumo_validate_proba(teacher(x[qry, , drop = FALSE]), k)
        } else {
          torch::with_no_grad(as.matrix(.kogumo_cls_forward(
            teacher, x[ctx, , drop = FALSE], codes[ctx],
            x[qry, , drop = FALSE], k)$cpu()))
        }
        teacher_t <- torch::torch_tensor(
          teacher_p, dtype = torch::torch_float())
        soft_teacher <- torch::nnf_softmax(
          torch::torch_log(teacher_t$clamp(min = .kogumo_eps)) /
            temperature, dim = -1L)
        soft_student <- torch::nnf_log_softmax(
          log_p / temperature, dim = -1L)
        loss <- loss + distill_alpha * temperature^2 *
          torch::nnf_kl_div(soft_student, soft_teacher,
                            reduction = "batchmean")
      }
      optimizer$zero_grad()
      loss$backward()
      torch::nn_utils_clip_grad_norm_(model$parameters, 1.0)
      optimizer$step()
    }
    value <- evaluate()
    history$val_log_loss <- c(history$val_log_loss, value)
    if (value < best) {
      best <- value
      best_state <- .kogumo_snapshot_state(model)
    }
  }
  .kogumo_restore_state(model, best_state)
  model$eval()
  history$best_val_log_loss <- best
  history$classes <- encoded$classes
  list(model = model, history = history)
}

#' Stage-3 diet training for classification
#'
#' Many related tables, mixed donor context, whole tables held out,
#' selection on held-out-table log loss, optional multi-seed soup.
#' Defaults carry the regression strong-dose recipe (lr 1e-4, 450
#' steps); that dose is validated for regression, not yet for
#' classification, so validate lr on held-out tables.
#' @inheritParams kogumo_finetune_classifier
#' @param tables List of data frames with `target` column or
#'   `list(x = , y = )` elements, sharing schema and label set.
#' @param target Target column name.
#' @param validation_tables Optional held-out tables.
#' @param static_cols Per-table constant spec columns.
#' @param steps Optimizer steps.
#' @param donor_frac Donor fraction of context.
#' @param val_table_frac Held-out table fraction.
#' @param eval_every Validation cadence.
#' @param n_seeds Soup members.
#' @return List with `model` and `history`.
#' @export
kogumo_diet_classifier <- function(
    model, tables, target = "target", validation_tables = NULL,
    static_cols = NULL, lr = 1e-4, steps = 450,
    context_size = 1024, query_size = 256, donor_frac = 0.5,
    val_table_frac = 0.2, eval_every = 50, seed = 0, n_seeds = 1,
    class_weight = NULL, weight_decay = 0) {
  if (length(static_cols) && donor_frac == 0) {
    stop("static_cols need donor context; keep donor_frac > 0")
  }
  normalize <- function(raw_tables) {
    lapply(raw_tables, function(table) {
      if (is.data.frame(table)) {
        y <- table[[target]]
        x <- as.matrix(table[, setdiff(names(table), target),
                             drop = FALSE])
      } else {
        x <- as.matrix(table$x)
        y <- table$y
      }
      storage.mode(x) <- "double"
      list(x = x, y = y, feature_names = colnames(x))
    })
  }
  train_raw <- normalize(tables)
  feature_names <- train_raw[[1L]]$feature_names
  all_labels <- unlist(lapply(train_raw, function(t) t$y))
  classes <- kogumo_encode_labels(all_labels)$classes
  encode_tables <- function(raw) {
    lapply(raw, function(t) {
      if (!identical(t$feature_names, feature_names)) {
        stop("all tables must share a schema")
      }
      list(x = t$x,
           y = kogumo_encode_labels(t$y, classes = classes)$codes)
    })
  }
  train_tables <- encode_tables(train_raw)
  if (!is.null(validation_tables)) {
    val_tables <- encode_tables(normalize(validation_tables))
  } else {
    if (length(train_tables) < 3L) {
      stop("splitting validation by table needs >= 3 tables")
    }
    set.seed(seed)
    order <- sample.int(length(train_tables))
    n_val <- min(length(train_tables) - 2L,
                 max(1L, as.integer(round(
                   val_table_frac * length(train_tables)))))
    val_idx <- sort(order[seq_len(n_val)])
    val_tables <- train_tables[val_idx]
    train_tables <- train_tables[-val_idx]
  }
  if (length(static_cols)) {
    unknown <- setdiff(static_cols, feature_names)
    if (length(unknown)) {
      stop("static_cols not in schema: ",
           paste(unknown, collapse = ", "))
    }
  }
  k <- length(classes)
  weights <- NULL
  if (!is.null(class_weight)) {
    pooled <- unlist(lapply(train_tables, function(t) t$y))
    weights <- torch::torch_tensor(
      kogumo_class_weights(pooled, mode = class_weight),
      dtype = torch::torch_float())
  }
  set.seed(seed + 7919L)
  val_episodes <- lapply(val_tables, function(table) {
    .kogumo_diet_episode(train_tables, table, context_size,
                         query_size, donor_frac, FALSE)
  })
  validation_log_loss <- function(active_model) {
    active_model$eval()
    set.seed(seed + 999983L)
    losses <- vapply(val_episodes, function(episode) {
      proba <- torch::with_no_grad(as.matrix(.kogumo_cls_forward(
        active_model, episode$x_context,
        as.integer(episode$y_context), episode$x_query, k)$cpu()))
      kogumo_log_loss(as.integer(episode$y_query), proba)
    }, numeric(1))
    mean(losses)
  }
  train_one <- function(active_model, run_seed) {
    set.seed(run_seed)
    torch::torch_manual_seed(run_seed)
    trainable <- names(active_model$named_parameters())
    .kogumo_set_requires_grad(active_model, trainable)
    optimizer <- torch::optim_adamw(
      unname(active_model$named_parameters()[trainable]),
      lr = lr, weight_decay = weight_decay)
    val_steps <- 0L
    val_losses <- validation_log_loss(active_model)
    best <- val_losses[1L]
    best_step <- 0L
    best_state <- .kogumo_snapshot_state(active_model)
    for (step in seq_len(steps)) {
      active_model$train()
      table <- train_tables[[sample.int(length(train_tables), 1L)]]
      episode <- .kogumo_diet_episode(
        train_tables, table, context_size, query_size, donor_frac,
        FALSE)
      perm <- sample.int(ncol(episode$x_context))
      proba <- .kogumo_cls_forward(
        active_model, episode$x_context[, perm, drop = FALSE],
        as.integer(episode$y_context),
        episode$x_query[, perm, drop = FALSE], k)
      loss <- torch::nnf_nll_loss(
        torch::torch_log(proba$clamp(min = .kogumo_eps)),
        torch::torch_tensor(as.integer(episode$y_query),
                            dtype = torch::torch_long()),
        weight = weights)
      optimizer$zero_grad()
      loss$backward()
      torch::nn_utils_clip_grad_norm_(active_model$parameters, 1.0)
      optimizer$step()
      if (step %% eval_every == 0L || step == steps) {
        value <- validation_log_loss(active_model)
        val_steps <- c(val_steps, as.integer(step))
        val_losses <- c(val_losses, value)
        if (value < best) {
          best <- value
          best_step <- as.integer(step)
          best_state <- .kogumo_snapshot_state(active_model)
        }
      }
    }
    .kogumo_restore_state(active_model, best_state)
    active_model$eval()
    list(val_steps = val_steps, val_log_loss = val_losses,
         best_val_log_loss = best, best_step = best_step,
         seed = run_seed)
  }
  seed_histories <- list()
  soup_val <- NULL
  if (n_seeds == 1L) {
    history <- train_one(model, seed)
    seed_histories <- list(history)
  } else {
    states <- list()
    for (s in seq_len(n_seeds)) {
      member <- kogumo_classifier_model(model$cfg$tier)
      .kogumo_restore_state(member, .kogumo_snapshot_state(model))
      seed_histories[[s]] <- train_one(member, seed + s - 1L)
      states[[s]] <- .kogumo_snapshot_state(member)
    }
    soup <- lapply(names(states[[1L]]), function(name) {
      tensors <- lapply(states, function(state) state[[name]])
      if (tensors[[1L]]$is_floating_point()) {
        Reduce(`+`, tensors) / length(tensors)
      } else {
        tensors[[1L]]
      }
    })
    names(soup) <- names(states[[1L]])
    .kogumo_restore_state(model, soup)
    model$eval()
    soup_val <- validation_log_loss(model)
    history <- seed_histories[[1L]]
  }
  result <- list(
    val_steps = history$val_steps,
    val_log_loss = history$val_log_loss,
    best_val_log_loss = history$best_val_log_loss,
    best_step = history$best_step,
    initial_val_log_loss = history$val_log_loss[1L],
    seed_histories = seed_histories,
    soup_val_log_loss = soup_val,
    classes = classes,
    config = list(lr = lr, steps = steps,
                  context_size = context_size,
                  query_size = query_size, donor_frac = donor_frac,
                  seed = seed, n_seeds = n_seeds,
                  n_train_tables = length(train_tables),
                  n_validation_tables = length(val_tables),
                  feature_names = feature_names))
  list(model = model, history = result)
}

#' Reliability diagram for classification calibration
#' @param reliability From `kogumo_reliability()`.
#' @return A ggplot object. The frame is the source of truth.
#' @export
kogumo_plot_classification_calibration <- function(reliability) {
  .kogumo_require_ggplot2()
  frame <- reliability
  frame$class <- as.character(frame$class)
  ggplot2::ggplot(
    frame,
    ggplot2::aes(x = .data$mean_predicted,
                 y = .data$observed_frequency,
                 color = .data$class, group = .data$class)) +
    ggplot2::geom_abline(slope = 1, intercept = 0,
                         color = "#666666", linetype = "dashed") +
    ggplot2::geom_line() +
    ggplot2::geom_point(ggplot2::aes(size = .data$count),
                        alpha = 0.7) +
    ggplot2::coord_fixed(xlim = c(0, 1), ylim = c(0, 1)) +
    ggplot2::labs(
      title = "Classification calibration (reliability)",
      x = "Mean predicted probability",
      y = "Observed frequency", color = "Class",
      size = "Rows in bin") +
    ggplot2::theme_minimal()
}
