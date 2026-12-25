# SPDX-License-Identifier: Apache-2.0
# Inference recipe translated from sdm default_recipe as shrunk by
# kogumo (SelectColumns max 100, RankGaussian max_knots 1024).
# Numerical features only, matching the Python wrapper.
# Per estimator e (0-based), feature pipeline:
#   cast double, drop constant columns (fit on context),
#   standardize (eps 1e-6), clip [-100, 100],
#   Choice round-robin by e %% 4: identity / Yeo-Johnson power /
#     robust scale + saturate clip [-3, 3] / rank Gaussian,
#   ClipSigma log threshold 4, flip sign per column,
#   shuffle columns (latin), select first 100, cast float32.
# Target: standardize, flip sign per estimator.
# Output: sort quantiles, trimmed average over estimators,
# inverse target transform.

.finite_stats <- function(x) {
  finite <- is.finite(x)
  count <- colSums(finite)
  x0 <- ifelse(finite, x, 0)
  mean <- colSums(x0) / pmax(count, 1)
  mean[count == 0] <- 0
  centered <- ifelse(finite, sweep(x, 2L, mean), 0)
  var <- colSums(centered^2) / pmax(count, 1)
  var[count == 0] <- 0
  list(count = count, mean = mean, var = var)
}

.constant_mask <- function(var, mean, count) {
  eps <- .Machine$double.eps
  var <= count * eps * var + (count * mean * eps)^2
}

.standardize_fit <- function(x, eps = 0) {
  stats <- .finite_stats(x)
  scale <- sqrt(stats$var)
  if (eps == 0) {
    scale[.constant_mask(stats$var, stats$mean, stats$count)] <- 1
  } else {
    scale <- scale + eps
  }
  list(mean = stats$mean, scale = scale)
}

.standardize_apply <- function(x, fit) {
  sweep(sweep(x, 2L, fit$mean), 2L, fit$scale, `/`)
}

.drop_constant_fit <- function(x) {
  if (nrow(x) <= 1L) return(seq_len(ncol(x)))
  different <- apply(x, 2L, function(col) any(col != col[1L]))
  all_na <- apply(x, 2L, function(col) all(is.na(col)))
  which(different & !all_na)
}

# Yeo-Johnson power transform with golden-section lambda search,
# matching sdm PowerTransform (44 steps, standardize after).
.yeojohnson <- function(x, lambda) {
  out <- matrix(NA_real_, nrow(x), ncol(x))
  for (j in seq_len(ncol(x))) {
    lam <- lambda[j]
    v <- x[, j]
    pos <- !is.na(v) & v >= 0
    neg <- !is.na(v) & v < 0
    eps <- .Machine$double.eps
    if (abs(lam) < eps) {
      out[pos, j] <- log1p(v[pos])
    } else {
      out[pos, j] <- ((v[pos] + 1)^lam - 1) / lam
    }
    if (abs(2 - lam) < eps) {
      out[neg, j] <- -log1p(-v[neg])
    } else {
      out[neg, j] <- -((-v[neg] + 1)^(2 - lam) - 1) / (2 - lam)
    }
  }
  out
}

.power_fit <- function(x) {
  stats <- .finite_stats(x)
  constant <- .constant_mask(stats$var, stats$mean, stats$count)
  lambda <- numeric(ncol(x))
  for (j in seq_len(ncol(x))) {
    if (constant[j]) {
      lambda[j] <- 1
      next
    }
    v <- x[is.finite(x[, j]), j]
    max_abs <- max(abs(v))
    log1p_max <- if (max_abs == 0) 1 else log1p(20 * max_abs)
    log_eps <- log(.Machine$double.eps)
    log_tiny <- (log(.Machine$double.xmin) - log_eps) / 2
    log_max <- (log(.Machine$double.xmax) + log_eps) / 2
    pos_lower <- log_tiny / log1p_max
    pos_upper <- log_max / log1p_max
    any_negative <- any(v < 0)
    all_negative <- all(v < 0)
    if (all_negative) {
      lower <- 2 - pos_upper
      upper <- 2 - pos_lower
    } else if (any_negative) {
      lower <- max(2 - pos_upper, pos_lower)
      upper <- min(2 - lower, pos_upper)
    } else {
      lower <- pos_lower
      upper <- pos_upper
    }
    loglike <- function(lam) {
      transformed <- .yeojohnson(matrix(v, ncol = 1L), lam)[, 1L]
      m <- mean(transformed)
      variance <- mean((transformed - m)^2)
      if (!is.finite(variance) || variance < .Machine$double.xmin) {
        return(-Inf)
      }
      -length(v) / 2 * log(variance) +
        (lam - 1) * sum(sign(v) * log1p(abs(v)))
    }
    invphi <- (sqrt(5) - 1) / 2
    span <- (upper - lower) * invphi
    c_point <- upper - span
    d_point <- lower + span
    fc <- loglike(c_point)
    fd <- loglike(d_point)
    for (step in seq_len(44L)) {
      if (fc < fd) {
        lower <- c_point
        c_point <- d_point
        fc <- fd
        span <- (upper - lower) * invphi
        d_point <- lower + span
        fd <- loglike(d_point)
      } else {
        upper <- d_point
        d_point <- c_point
        fd <- fc
        span <- (upper - lower) * invphi
        c_point <- upper - span
        fc <- loglike(c_point)
      }
    }
    lambda[j] <- (lower + upper) / 2
  }
  transformed <- .yeojohnson(x, lambda)
  stats2 <- .finite_stats(transformed)
  scale <- sqrt(stats2$var)
  scale[.constant_mask(stats2$var, stats2$mean, stats2$count)] <- 1
  list(lambda = lambda, mean = stats2$mean, scale = scale)
}

.power_apply <- function(x, fit) {
  out <- .standardize_apply(.yeojohnson(x, fit$lambda),
                            list(mean = fit$mean, scale = fit$scale))
  bound <- .Machine$double.xmax
  pmin(pmax(out, -bound), bound)
}

.robust_fit <- function(x) {
  median <- apply(x, 2L, function(col) {
    stats::quantile(col[is.finite(col)], 0.5, names = FALSE,
                    type = 7)
  })
  lower <- apply(x, 2L, function(col) {
    stats::quantile(col[is.finite(col)], 0.25, names = FALSE,
                    type = 7)
  })
  upper <- apply(x, 2L, function(col) {
    stats::quantile(col[is.finite(col)], 0.75, names = FALSE,
                    type = 7)
  })
  scale <- ifelse(lower == upper, 1, upper - lower)
  list(median = median, scale = scale)
}

.saturate_clip <- function(x, bound = 3) {
  unit <- x / bound
  unit / sqrt(1 + unit^2) * bound
}

# Rank Gaussian: mid-rank probabilities, knot selection at evenly
# spaced normal quantiles when distinct values exceed max_knots,
# linear interpolation clamped to endpoint probabilities.
.rank_gaussian_fit <- function(x, max_knots = 1024L) {
  knots <- vector("list", ncol(x))
  for (j in seq_len(ncol(x))) {
    v <- sort(x[is.finite(x[, j]), j])
    n <- length(v)
    if (n == 0L) {
      knots[[j]] <- list(values = NA_real_, probs = NA_real_)
      next
    }
    left <- findInterval(v, v, left.open = TRUE)
    right <- findInterval(v, v)
    probs <- (left + right) / (2 * n)
    probs <- pmin(probs, 1 - .Machine$double.eps)
    if (n <= max_knots) {
      positions <- seq_len(n)
    } else {
      distinct_values <- unique(v)
      if (length(distinct_values) <= max_knots) {
        positions <- match(distinct_values, v)
        positions <- c(positions,
                       rep(n, max_knots - length(positions)))
      } else {
        steps <- 0:(max_knots - 1L)
        lower_q <- stats::qnorm(probs[1L])
        upper_q <- stats::qnorm(probs[n])
        targets <- stats::pnorm(
          lower_q + (upper_q - lower_q) * steps / (max_knots - 1L))
        above <- pmin(findInterval(targets, probs) + 1L, n)
        below <- pmax(above - 1L, 1L)
        closer <- (targets - probs[below]) < (probs[above] - targets)
        positions <- ifelse(closer, below, above)
        positions[1L] <- 1L
        positions[max_knots] <- n
      }
    }
    knots[[j]] <- list(values = v[positions], probs = probs[positions])
  }
  knots
}

.rank_gaussian_apply <- function(x, knots) {
  out <- matrix(NA_real_, nrow(x), ncol(x))
  for (j in seq_len(ncol(x))) {
    knot <- knots[[j]]
    if (length(knot$values) == 1L && is.na(knot$values)) next
    probs <- stats::approx(knot$values, knot$probs, xout = x[, j],
                           rule = 2, ties = "ordered")$y
    out[, j] <- stats::qnorm(probs)
    out[is.na(x[, j]), j] <- NA_real_
  }
  out
}

.clip_sigma_fit <- function(x, threshold = 4) {
  finite <- is.finite(x)
  count <- colSums(finite)
  x0 <- ifelse(finite, x, 0)
  mean <- colSums(x0) / pmax(count, 1)
  mean[count == 0] <- 0
  centered <- ifelse(finite, sweep(x, 2L, mean), 0)
  var <- colSums(centered^2) / pmax(count - 1, 1)
  std <- pmax(sqrt(var), 1e-6)
  lower <- mean - threshold * std
  upper <- mean + threshold * std
  keep <- finite & sweep(x, 2L, lower, `>=`) & sweep(x, 2L, upper, `<=`)
  keep[is.na(keep)] <- FALSE
  kept_count <- colSums(keep)
  kept_mean <- colSums(ifelse(keep, x, 0)) / pmax(kept_count, 1)
  kept_centered <- ifelse(keep, sweep(x, 2L, kept_mean), 0)
  kept_var <- colSums(kept_centered^2) / pmax(kept_count - 1, 1)
  kept_std <- pmax(sqrt(kept_var), 1e-6)
  has_kept <- kept_count > 0
  mean <- ifelse(has_kept, kept_mean, mean)
  std <- ifelse(has_kept, kept_std, std)
  list(lower = mean - threshold * std, upper = mean + threshold * std)
}

.clip_sigma_apply <- function(x, fit) {
  log_abs <- log1p(abs(x))
  lower <- sweep(-log_abs, 2L, fit$lower, `+`)
  upper <- sweep(log_abs, 2L, fit$upper, `+`)
  pmin(pmax(x, lower), upper)
}

# Latin column permutations across estimators, matching
# ShuffleColumns(method = "latin") structure. Random draws use R's
# RNG; set seed in kogumo_fit for reproducibility.
.latin_permutations <- function(n_estimators, n_features) {
  if (n_features <= 1L) {
    return(replicate(n_estimators, seq_len(n_features),
                     simplify = FALSE))
  }
  base_rank <- sample.int(n_features)
  row_rank <- sample.int(n_features)
  lapply(0:(n_estimators - 1L), function(member) {
    pattern <- member %% n_features
    base_rank[((pattern - (row_rank - 1L)) %% n_features) + 1L]
  })
}

# Fit the recipe on context data. Returns per-estimator transforms.
.kogumo_recipe_fit <- function(x_context, y_context, n_estimators,
                               max_columns = 100L) {
  x_context <- as.matrix(x_context)
  storage.mode(x_context) <- "double"
  kept <- .drop_constant_fit(x_context)
  x_kept <- x_context[, kept, drop = FALSE]
  standardize <- .standardize_fit(x_kept, eps = 1e-6)
  x_std <- pmin(pmax(.standardize_apply(x_kept, standardize),
                     -100), 100)
  target_fit <- .standardize_fit(matrix(y_context, ncol = 1L), eps = 0)
  estimators <- vector("list", n_estimators)
  permutations <- .latin_permutations(n_estimators, length(kept))
  for (e in seq_len(n_estimators)) {
    option <- (e - 1L) %% 4L
    choice_fit <- NULL
    x_choice <- x_std
    if (option == 1L) {
      choice_fit <- .power_fit(x_std)
      x_choice <- .power_apply(x_std, choice_fit)
    } else if (option == 2L) {
      choice_fit <- .robust_fit(x_std)
      x_choice <- .saturate_clip(
        sweep(sweep(x_std, 2L, choice_fit$median), 2L,
              choice_fit$scale, `/`), 3)
    } else if (option == 3L) {
      choice_fit <- .rank_gaussian_fit(x_std, max_knots = 1024L)
      x_choice <- .rank_gaussian_apply(x_std, choice_fit)
    }
    clip_fit <- .clip_sigma_fit(x_choice, threshold = 4)
    signs <- ifelse(stats::runif(length(kept)) < 0.5, -1, 1)
    target_sign <- ifelse(stats::runif(1L) < 0.5, -1, 1)
    estimators[[e]] <- list(
      option = option, choice_fit = choice_fit, clip_fit = clip_fit,
      signs = signs, permutation = permutations[[e]],
      target_sign = target_sign
    )
  }
  list(kept = kept, standardize = standardize,
       target_mean = target_fit$mean[1L],
       target_scale = target_fit$scale[1L],
       estimators = estimators, max_columns = max_columns,
       n_features = ncol(x_context))
}

# Transform a feature matrix for one estimator. Returns matrix with
# at most max_columns columns.
.kogumo_recipe_transform <- function(recipe, x, estimator) {
  x <- as.matrix(x)
  storage.mode(x) <- "double"
  est <- recipe$estimators[[estimator]]
  x_kept <- x[, recipe$kept, drop = FALSE]
  out <- pmin(pmax(.standardize_apply(x_kept, recipe$standardize),
                   -100), 100)
  if (est$option == 1L) {
    out <- .power_apply(out, est$choice_fit)
  } else if (est$option == 2L) {
    out <- .saturate_clip(
      sweep(sweep(out, 2L, est$choice_fit$median), 2L,
            est$choice_fit$scale, `/`), 3)
  } else if (est$option == 3L) {
    out <- .rank_gaussian_apply(out, est$choice_fit)
  }
  out <- .clip_sigma_apply(out, est$clip_fit)
  out <- sweep(out, 2L, est$signs, `*`)
  out <- out[, est$permutation, drop = FALSE]
  if (ncol(out) > recipe$max_columns) {
    out <- out[, seq_len(recipe$max_columns), drop = FALSE]
  }
  out
}

.kogumo_target_transform <- function(recipe, y, estimator) {
  est <- recipe$estimators[[estimator]]
  (y - recipe$target_mean) / recipe$target_scale * est$target_sign
}

# Combine per-estimator quantile matrices [n_query, 99]: sort each
# estimator's quantiles, inverse target transform per estimator,
# trimmed mean across estimators (trim 0.2 each tail).
.kogumo_combine_estimators <- function(recipe, predictions) {
  n_estimators <- length(predictions)
  inverse <- lapply(seq_len(n_estimators), function(e) {
    est <- recipe$estimators[[e]]
    sorted <- t(apply(predictions[[e]], 1L, sort))
    inverse <- sorted * est$target_sign * recipe$target_scale +
      recipe$target_mean
    # A flipped target sign (-1) reverses quantile order under the
    # inverse transform, so sort again in original units. The scale
    # is positive, so this restores ascending quantiles per estimator
    # before combining across estimators.
    t(apply(inverse, 1L, sort))
  })
  if (n_estimators == 1L) return(inverse[[1L]])
  stacked <- array(unlist(inverse),
                   dim = c(nrow(inverse[[1L]]), 99L, n_estimators))
  cut <- as.integer(0.2 * n_estimators)
  apply(stacked, c(1L, 2L), function(values) {
    if (cut > 0L) {
      values <- sort(values)
      values <- values[(cut + 1L):(length(values) - cut)]
    }
    mean(values)
  })
}
