# SPDX-License-Identifier: Apache-2.0
# Stage-3 diet training, mirroring python/kogumo/diet.py. Continue
# training a checkpoint on many related tables that share a schema,
# with mixed donor context so static per-table specs vary inside the
# context, normalized pinball loss in recipe-transformed target space,
# and checkpoint selection on whole held-out tables.
#
# Loss scale note: .kogumo_finetune_step computes pinball in the batch
# recipe's transformed target space (standardized by context target
# scale), which is the normalized pinball the Python implementation
# computes by dividing by context target sd. Validation pinball uses
# the same transformed space, with the RNG reseeded before each
# evaluation so recipe redraws do not swamp step-to-step differences.

.kogumo_diet_normalize_table <- function(table, target, feature_names) {
  if (is.data.frame(table)) {
    if (!target %in% names(table)) {
      stop("table is missing target column '", target, "'; columns are ",
           paste(names(table), collapse = ", "))
    }
    y <- table[[target]]
    x <- table[, setdiff(names(table), target), drop = FALSE]
    x_mat <- .kogumo_as_feature_matrix(x, "table")
  } else if (is.list(table) && !is.null(table$x) && !is.null(table$y)) {
    x_mat <- .kogumo_as_feature_matrix(table$x, "table$x")
    y <- table$y
  } else {
    stop("each table must be a data frame containing the target column ",
         "or a list with x and y elements")
  }
  y_vec <- .kogumo_as_target(y, nrow(x_mat))
  if (nrow(x_mat) < 8L) stop("each table needs >= 8 rows")
  names_out <- colnames(x_mat)
  if (is.null(names_out)) {
    names_out <- if (!is.null(feature_names)) {
      feature_names
    } else {
      paste0("x", seq_len(ncol(x_mat)))
    }
    colnames(x_mat) <- names_out
  }
  list(x = x_mat, y = y_vec, names = names_out)
}

.kogumo_diet_normalize_tables <- function(tables, target) {
  if (!is.list(tables) || is.data.frame(tables) || length(tables) < 2L) {
    stop("diet training needs a list of at least 2 tables; more is better")
  }
  normalized <- list()
  feature_names <- NULL
  for (table in tables) {
    item <- .kogumo_diet_normalize_table(table, target, feature_names)
    if (is.null(feature_names)) {
      feature_names <- item$names
    } else if (!identical(item$names, feature_names)) {
      if (setequal(item$names, feature_names)) {
        item$x <- item$x[, feature_names, drop = FALSE]
      } else {
        stop("all tables must share a schema; expected ",
             paste(feature_names, collapse = ", "), ", got ",
             paste(item$names, collapse = ", "))
      }
    }
    normalized[[length(normalized) + 1L]] <- item[c("x", "y")]
  }
  list(tables = normalized, feature_names = feature_names)
}

.kogumo_diet_sample_rows <- function(n, k, temporal) {
  if (temporal) {
    start <- sample.int(max(1L, n - k + 1L), 1L)
    return(seq.int(start, min(n, start + k - 1L)))
  }
  if (k <= n) sample.int(n, k) else sample.int(n, k, replace = TRUE)
}

# One episode: mixed context (target rows plus donor blocks), query
# rows only from the target table. Temporal episodes take a contiguous
# target context block followed by the query block.
.kogumo_diet_episode <- function(train_tables, target_table, context_size,
                                 query_size, donor_frac, temporal,
                                 donor_pool = train_tables) {
  n_target_ctx <- max(8L, as.integer(round(context_size * (1 - donor_frac))))
  n_donor <- max(0L, context_size - n_target_ctx)
  n <- length(target_table$y)
  if (temporal) {
    if (n < n_target_ctx + query_size) {
      query_size <- max(8L, n %/% 4L)
      n_target_ctx <- max(8L, n - query_size)
    }
    need <- n_target_ctx + query_size
    start <- sample.int(max(1L, n - need + 1L), 1L)
    ctx_idx <- seq.int(start, start + n_target_ctx - 1L)
    qry_idx <- seq.int(start + n_target_ctx, start + need - 1L)
  } else if (n >= n_target_ctx + query_size) {
    picked <- sample.int(n, n_target_ctx + query_size)
    ctx_idx <- picked[seq_len(n_target_ctx)]
    qry_idx <- picked[(n_target_ctx + 1L):length(picked)]
  } else {
    ctx_idx <- .kogumo_diet_sample_rows(n, n_target_ctx, FALSE)
    qry_idx <- .kogumo_diet_sample_rows(n, query_size, FALSE)
  }
  x_parts <- list(target_table$x[ctx_idx, , drop = FALSE])
  y_parts <- list(target_table$y[ctx_idx])
  if (n_donor > 0L && length(donor_pool) > 0L) {
    n_blocks <- min(4L, length(donor_pool))
    block <- as.integer(ceiling(n_donor / n_blocks))
    remaining <- n_donor
    donor_idx <- sample.int(length(donor_pool), n_blocks,
                            replace = length(donor_pool) < n_blocks)
    for (d in donor_idx) {
      if (remaining <= 0L) break
      take <- min(block, remaining)
      donor <- donor_pool[[d]]
      rows <- .kogumo_diet_sample_rows(length(donor$y), take, temporal)
      x_parts[[length(x_parts) + 1L]] <- donor$x[rows, , drop = FALSE]
      y_parts[[length(y_parts) + 1L]] <- donor$y[rows]
      remaining <- remaining - take
    }
  }
  list(x_context = do.call(rbind, x_parts),
       y_context = unlist(y_parts),
       x_query = target_table$x[qry_idx, , drop = FALSE],
       y_query = target_table$y[qry_idx])
}

# Normalized pinball on fixed validation episodes. The RNG is reseeded
# before evaluating so every checkpoint is scored under the same
# recipe draws.
.kogumo_diet_val_pinball <- function(model, episodes, seed) {
  set.seed(seed + 999983L)
  torch::torch_manual_seed(seed + 999983L)
  levels <- torch::torch_tensor(seq(0.01, 0.99, by = 0.01),
                                dtype = torch::torch_float())
  model$eval()
  values <- vapply(episodes, function(episode) {
    batch <- .kogumo_prepare_batch(episode$x_context, episode$y_context,
                                   episode$x_query)
    out <- torch::with_no_grad(
      .kogumo_batch_quantiles(model, batch$x_tensor, batch$y_tensor))
    y_q <- .kogumo_target_transform(batch$recipe, episode$y_query, 1L)
    y_tensor <- torch::torch_tensor(y_q, dtype = torch::torch_float())
    diff <- y_tensor$unsqueeze(2L) - out
    as.numeric(torch::torch_maximum(levels * diff,
                                    (levels - 1) * diff)$mean()$cpu())
  }, numeric(1L))
  mean(values)
}

.kogumo_diet_train_one <- function(model, train_tables, val_episodes,
                                   steps, lr, context_size, query_size,
                                   donor_frac, temporal, eval_every,
                                   seed, weight_decay) {
  set.seed(seed)
  torch::torch_manual_seed(seed)
  trainable <- .kogumo_trainable_names(names(model$named_parameters()),
                                       "none")
  .kogumo_set_requires_grad(model, trainable)
  optimizer <- torch::optim_adamw(
    unname(model$named_parameters()[trainable]),
    lr = lr, weight_decay = weight_decay)
  levels <- torch::torch_tensor(seq(0.01, 0.99, by = 0.01),
                                dtype = torch::torch_float())
  val_steps <- integer(0L)
  val_pinball <- numeric(0L)
  evaluate <- function(step) {
    value <- .kogumo_diet_val_pinball(model, val_episodes, seed)
    val_steps <<- c(val_steps, as.integer(step))
    val_pinball <<- c(val_pinball, value)
    # Restore the training RNG stream shape after reseeding for eval.
    set.seed(seed + 100000L + as.integer(step))
    value
  }
  best <- evaluate(0L)
  best_step <- 0L
  best_state <- .kogumo_snapshot_state(model)
  for (step in seq_len(steps)) {
    model$train()
    target <- train_tables[[sample.int(length(train_tables), 1L)]]
    episode <- .kogumo_diet_episode(train_tables, target, context_size,
                                    query_size, donor_frac, temporal)
    # Column permutation per episode, same for context and query. The
    # recipe permutes again per estimator; this keeps the diet honest
    # about column order at the episode level, matching Python.
    perm <- sample.int(ncol(episode$x_context))
    episode$x_context <- episode$x_context[, perm, drop = FALSE]
    episode$x_query <- episode$x_query[, perm, drop = FALSE]
    .kogumo_finetune_step(model, NULL, optimizer,
                          episode$x_context, episode$y_context,
                          episode$x_query, episode$y_query,
                          "pinball", 1, levels)
    if (step %% eval_every == 0L || step == steps) {
      value <- evaluate(step)
      if (value < best) {
        best <- value
        best_step <- as.integer(step)
        best_state <- .kogumo_snapshot_state(model)
      }
    }
  }
  .kogumo_restore_state(model, best_state)
  model$eval()
  list(val_steps = val_steps, val_pinball = val_pinball,
       best_val_pinball = best, best_step = best_step, seed = seed)
}

#' Stage-3 diet training on a family of related tables
#'
#' Continue training a pretrained checkpoint on many related tables
#' that share a schema (stations in a bike-share system, survey areas
#' in a census release, stores in a retail chain), so the checkpoint
#' specializes to that family while staying a general in-context model
#' for new tables from the same family. Mirrors `diet_train()` in the
#' Python package, with identical defaults.
#'
#' @details
#' Recommended setup, from the package experiments (bike-share
#' stations with a held-out city, census survey areas with held-out
#' states):
#' \itemize{
#'   \item Many tables, not one. Tens minimum, hundreds is better.
#'     Hold out whole tables for validation; row-level splits leak
#'     table identity and flatter the result.
#'   \item Full fine-tuning at a strong dose: `lr = 1e-4`,
#'     `steps = 450`. Gentle rates around 1e-6 to 2e-6 move the
#'     checkpoint too little to matter; 1e-3 breaks it. Dose is
#'     family-dependent: validate `lr` on held-out tables before
#'     trusting a diet, and check a generic task before and after if
#'     forgetting matters to you.
#'   \item Mixed donor context. Static per-table specs (coordinates,
#'     capacity, region codes) are constant inside one table, and
#'     constant columns carry no signal. Each episode mixes context
#'     rows from the target table with donor blocks from other tables
#'     (`donor_frac = 0.5`), so specs vary inside the context and the
#'     model can learn to use them.
#'   \item Normalized pinball loss, checkpoint selection on held-out
#'     tables, so larger-scale tables do not dominate and the returned
#'     weights are never worse on validation than the starting
#'     checkpoint.
#'   \item Optional multi-seed soup (`n_seeds > 1`): train several
#'     seeds from the same starting checkpoint and average the
#'     weights. In experiments the soup beat every single seed.
#' }
#' Honest limits: gains at the recommended dose were real but modest,
#' aggregate totals over a whole held-out city did not improve in the
#' bike test, and static specs helped on census areas while tying a
#' no-specs ablation on bike stations. A diet is a specialization step
#' with a validation gate, not a guarantee. Persist adapted weights
#' with `kogumo_save_weights()` and reload through `weights_path`.
#'
#' @param object A `kogumo_fit` object from `kogumo_use()` or
#'   `kogumo_fit()`. Its weights are updated in place; its stored
#'   context and recipe are kept, so predictions use the adapted
#'   weights immediately.
#' @param tables List of data frames sharing a schema and containing
#'   the `target` column, or a list of `list(x = , y = )` elements.
#' @param target Name of the target column in data-frame tables.
#' @param validation_tables Optional list of held-out tables, same
#'   format. Default splits whole tables off `tables` by
#'   `val_table_frac`.
#' @param static_cols Names of per-table constant spec columns. They
#'   only carry signal under mixed donor context, so `donor_frac` must
#'   be positive when static columns are declared.
#' @param lr AdamW learning rate. Recommended `1e-4`; see Details.
#' @param steps Optimizer steps (episodes). Recommended 450.
#' @param context_size Context rows per episode, target plus donors.
#' @param query_size Query rows per episode, from the target table.
#' @param donor_frac Fraction of context rows drawn as donor blocks
#'   from other tables.
#' @param val_table_frac Fraction of tables held out for validation
#'   when `validation_tables` is not supplied.
#' @param eval_every Validation pinball is evaluated at step 0, every
#'   `eval_every` steps, and at the end.
#' @param seed Seed for the table split, episode sampling, and recipe
#'   randomization.
#' @param n_seeds Seeds to train and weight-average (model soup).
#' @param temporal If `TRUE`, episodes take a contiguous target
#'   context block followed by the query block, for time-ordered
#'   tables. Default `FALSE` samples iid rows.
#' @param weight_decay AdamW weight decay.
#' @return The updated `kogumo_fit` object, with adapted weights and a
#'   `diet_history` list: `val_steps`, `val_pinball`,
#'   `best_val_pinball`, `best_step`, `initial_val_pinball`,
#'   `seed_histories`, `soup_val_pinball`, and `config`.
#' @export
kogumo_diet <- function(object, tables, target = "target",
                        validation_tables = NULL, static_cols = NULL,
                        lr = 1e-4, steps = 450, context_size = 1024,
                        query_size = 256, donor_frac = 0.5,
                        val_table_frac = 0.2, eval_every = 50,
                        seed = 0, n_seeds = 1, temporal = FALSE,
                        weight_decay = 0) {
  if (!inherits(object, "kogumo_fit") || is.null(object$model)) {
    stop("object must be a kogumo_fit object")
  }
  if (steps < 0 || eval_every < 1 || n_seeds < 1) {
    stop("steps >= 0, eval_every >= 1, n_seeds >= 1 required")
  }
  if (donor_frac < 0 || donor_frac >= 1) {
    stop("donor_frac must be in [0, 1)")
  }
  if (length(static_cols) > 0L && donor_frac == 0) {
    stop("static_cols are constant within a table and carry no signal ",
         "without donor context; keep donor_frac > 0 (default 0.5)")
  }
  normalized <- .kogumo_diet_normalize_tables(tables, target)
  train_tables <- normalized$tables
  feature_names <- normalized$feature_names
  if (length(static_cols) > 0L) {
    unknown <- setdiff(static_cols, feature_names)
    if (length(unknown) > 0L) {
      stop("static_cols not in table schema: ",
           paste(unknown, collapse = ", "))
    }
  }
  if (!is.null(validation_tables)) {
    val_normalized <- .kogumo_diet_normalize_tables(validation_tables,
                                                    target)
    if (!identical(val_normalized$feature_names, feature_names)) {
      stop("validation tables must share the training schema")
    }
    val_tables <- val_normalized$tables
  } else {
    if (length(train_tables) < 3L) {
      stop("splitting validation by table needs >= 3 tables; ",
           "pass validation_tables explicitly for fewer")
    }
    set.seed(seed)
    order <- sample.int(length(train_tables))
    n_val <- min(length(train_tables) - 2L,
                 max(1L, as.integer(round(val_table_frac *
                                            length(train_tables)))))
    val_idx <- sort(order[seq_len(n_val)])
    val_tables <- train_tables[val_idx]
    train_tables <- train_tables[-val_idx]
  }

  # Fixed validation episodes, identical at every evaluation.
  set.seed(seed + 7919L)
  val_episodes <- lapply(val_tables, function(table) {
    .kogumo_diet_episode(train_tables, table, context_size, query_size,
                         donor_frac, temporal, donor_pool = train_tables)
  })

  model <- object$model
  original_rg <- .kogumo_requires_grad(model)
  finished <- FALSE
  on.exit({
    if (!finished) {
      tryCatch(.kogumo_restore_requires_grad(model, original_rg),
               error = function(e) NULL)
      tryCatch(model$eval(), error = function(e) NULL)
    }
  }, add = TRUE)

  seed_histories <- list()
  soup_val <- NULL
  if (n_seeds == 1L) {
    history <- .kogumo_diet_train_one(
      model, train_tables, val_episodes, steps, lr, context_size,
      query_size, donor_frac, temporal, eval_every, seed, weight_decay)
    seed_histories[[1L]] <- history
  } else {
    initial_state <- .kogumo_snapshot_state(model)
    states <- list()
    for (s in seq_len(n_seeds)) {
      .kogumo_restore_state(model, initial_state)
      history <- .kogumo_diet_train_one(
        model, train_tables, val_episodes, steps, lr, context_size,
        query_size, donor_frac, temporal, eval_every, seed + s - 1L,
        weight_decay)
      seed_histories[[s]] <- history
      states[[s]] <- .kogumo_snapshot_state(model)
    }
    soup <- lapply(names(states[[1L]]), function(name) {
      tensors <- lapply(states, `[[`, name)
      if (tensors[[1L]]$is_floating_point()) {
        Reduce(`+`, tensors) / length(tensors)
      } else {
        tensors[[1L]]
      }
    })
    names(soup) <- names(states[[1L]])
    .kogumo_restore_state(model, soup)
    model$eval()
    soup_val <- .kogumo_diet_val_pinball(model, val_episodes, seed)
    history <- seed_histories[[1L]]
  }
  .kogumo_restore_requires_grad(model, original_rg)
  model$eval()

  updated <- object
  updated$diet_history <- list(
    val_steps = history$val_steps,
    val_pinball = history$val_pinball,
    best_val_pinball = history$best_val_pinball,
    best_step = history$best_step,
    initial_val_pinball = history$val_pinball[1L],
    seed_histories = seed_histories,
    soup_val_pinball = soup_val,
    config = list(
      lr = lr, steps = steps, context_size = context_size,
      query_size = query_size, donor_frac = donor_frac,
      val_table_frac = val_table_frac, eval_every = eval_every,
      seed = seed, n_seeds = n_seeds, temporal = temporal,
      weight_decay = weight_decay, target = target,
      static_cols = if (is.null(static_cols)) character(0L) else static_cols,
      n_train_tables = length(train_tables),
      n_validation_tables = length(val_tables),
      feature_names = feature_names
    )
  )
  finished <- TRUE
  updated
}
