# SPDX-License-Identifier: Apache-2.0
# Per-dataset fine-tuning and distillation, translated from
# python/kogumo/finetune.py. Carve a validation split from the pooled
# labeled data, repeatedly resample (context, query) batches from the
# rest, train through the model's own inference recipe (1 estimator
# per batch, refit on the sampled context), and keep the weights with
# the best validation RMSE. The initial (pre-training) validation RMSE
# is evaluated first, so the returned weights are never worse on the
# validation split than the starting checkpoint.
#
# Loss scale: the Python implementation computes its loss on
# quantiles inverse-transformed to original target units. Here the
# loss is computed in the batch recipe's transformed target space
# (standardized, possibly sign-flipped), against the transformed
# query targets. Model outputs are quantiles of the transformed
# target, so pinball loss needs no sorting or inverse transform in
# this space; sorting only matters when inverse-transforming, which
# the predict path (validation RMSE) already handles. A side benefit
# is that the loss magnitude does not depend on the target's units.
# Teacher quantiles are computed under the identical batch recipe and
# context, so student and teacher quantiles live in the same
# transformed space and their MSE is directly comparable.
#
# Parameter name patterns in the R module tree (zepto verified, same
# structure for every tier):
#   head: icl_block.head.0.weight, icl_block.head.0.bias,
#         icl_block.head.2.weight, icl_block.head.2.bias,
#         icl_block.norm.weight (final norm),
#         icl_block.y_lin.weight
#   icl:  everything under icl_block. (y_lin, layers.<i>.* with
#         mlp.0/1/3, query_norm, key_value_norm, attn.qkv_lin,
#         attn.out_lin, attn.query_scaling.head_scale, plus norm
#         and head above)
#   lora: low-rank deltas on icl_block.layers.<i>.mlp.1 and
#         icl_block.layers.<i>.mlp.3 (the MLP nn_linear layers),
#         plus the full head set above. Attention projections are
#         not wrapped: kogumo_attention reads qkv_lin$weight
#         directly, so wrapping it would not take effect, matching
#         the Python restriction to MLP Linears.
# RoPE inv_freq parameters (row_embedding.row_blocks.<i>.attn.
# query_transform.0.inv_freq and key_transform.0.inv_freq) are
# registered with requires_grad = FALSE and are never trained.

# LoRA wrapper around a frozen nn_linear: base(x) plus a trainable
# low-rank delta (alpha / rank) * x A^T B^T. Merged back into the
# base weight after training so the checkpoint stays a plain state
# dict with the original parameter names.
kogumo_lora_linear <- torch::nn_module(
  "kogumo_lora_linear",
  initialize = function(base, rank = 4L, alpha = 8) {
    self$base <- base
    self$rank <- rank
    self$scale <- alpha / rank
    self$lora_A <- torch::nn_parameter(
      torch::torch_randn(rank, base$in_features,
                         dtype = base$weight$dtype,
                         device = base$weight$device) * 0.02
    )
    self$lora_B <- torch::nn_parameter(
      torch::torch_zeros(base$out_features, rank,
                         dtype = base$weight$dtype,
                         device = base$weight$device)
    )
  },
  forward = function(x) {
    self$base(x) + self$scale * torch::torch_matmul(
      torch::torch_matmul(x, self$lora_A$t()), self$lora_B$t())
  },
  # Direct readers (attention slices qkv_lin$weight) must see the
  # merged weight, base plus LoRA delta, not the frozen base.
  active = list(
    weight = function() {
      self$base$weight +
        self$scale * torch::torch_matmul(self$lora_B, self$lora_A)
    },
    bias = function() self$base$bias,
    in_features = function() self$base$in_features,
    out_features = function() self$base$out_features
  ),
  merge = function() {
    torch::with_no_grad({
      delta <- self$scale * torch::torch_matmul(self$lora_B, self$lora_A)
      invisible(self$base$weight$add_(delta))
    })
    self$base
  }
)

.kogumo_head_pattern <-
  "^icl_block\\.(head\\.[0-9]+\\.(weight|bias)|norm\\.weight|y_lin\\.weight)$"

# Which named parameters train under each freeze mode. LoRA is
# resolved after wrapping, when lora_A / lora_B names exist.
.kogumo_trainable_names <- function(param_names, freeze) {
  inv_freq <- grepl("inv_freq$", param_names)
  switch(freeze,
         none = param_names[!inv_freq],
         head = param_names[grepl(.kogumo_head_pattern, param_names)],
         icl = param_names[grepl("^icl_block\\.", param_names) &
                             !inv_freq],
         lora = param_names[grepl("(^|\\.)lora_[AB]$", param_names) |
                              grepl(.kogumo_head_pattern, param_names)])
}

# Wrap every ICL MLP nn_linear (mlp.1 and mlp.3 in checkpoint names)
# with a LoRA holder. R torch nn_sequential retrieval is 1-based
# (mlp[[2]] is checkpoint mlp.1) but assignment keys are the 0-based
# checkpoint names (mlp[["1"]] <- holder), verified on torch 0.17.0.
.kogumo_apply_lora <- function(model, rank, alpha) {
  records <- list()
  layers <- model$icl_block$layers
  for (i in seq_len(length(layers))) {
    mlp <- layers[[i]]$mlp
    for (key in c("1", "3")) {
      position <- as.integer(key) + 1L
      base <- mlp[[position]]
      if (!inherits(base, "nn_linear")) {
        stop("expected nn_linear at icl_block.layers.", i - 1L,
             ".mlp.", key, " for LoRA, found ",
             paste(class(base), collapse = "/"))
      }
      holder <- kogumo_lora_linear(base, rank = rank, alpha = alpha)
      mlp[[key]] <- holder
      records[[length(records) + 1L]] <- list(
        mlp = mlp, key = key, position = position,
        holder = holder, base = base)
    }
  }
  records
}

# Merge LoRA deltas into base weights and restore plain nn_linear
# modules. Idempotent: records already unwrapped are skipped.
.kogumo_merge_lora <- function(records) {
  for (record in records) {
    current <- record$mlp[[record$position]]
    if (identical(current, record$holder)) {
      record$holder$merge()
      record$mlp[[record$key]] <- record$base
    }
  }
  invisible(NULL)
}

.kogumo_snapshot_state <- function(model) {
  lapply(model$named_parameters(),
         function(p) p$detach()$clone()$cpu())
}

.kogumo_restore_state <- function(model, state) {
  params <- model$named_parameters()
  if (!setequal(names(params), names(state))) {
    stop("cannot restore state: parameter names do not match")
  }
  torch::with_no_grad({
    for (name in names(params)) {
      invisible(params[[name]]$copy_(state[[name]]))
    }
  })
  invisible(model)
}

.kogumo_set_requires_grad <- function(model, trainable_names) {
  params <- model$named_parameters()
  for (name in names(params)) {
    invisible(params[[name]]$requires_grad_(name %in% trainable_names))
  }
  invisible(NULL)
}

.kogumo_requires_grad <- function(model) {
  vapply(model$named_parameters(),
         function(p) isTRUE(p$requires_grad), logical(1L))
}

.kogumo_restore_requires_grad <- function(model, original) {
  params <- model$named_parameters()
  for (name in intersect(names(params), names(original))) {
    invisible(params[[name]]$requires_grad_(isTRUE(original[[name]])))
  }
  invisible(NULL)
}

.kogumo_as_feature_matrix <- function(x, arg) {
  if (is.data.frame(x)) {
    numeric_col <- vapply(x, is.numeric, logical(1L))
    if (!all(numeric_col)) {
      stop(arg, " must have numeric columns only; non-numeric: ",
           paste(names(x)[!numeric_col], collapse = ", "))
    }
    x <- as.matrix(x)
  }
  x <- as.matrix(x)
  if (!is.numeric(x)) stop(arg, " must be numeric")
  if (ncol(x) < 1L) stop(arg, " must have at least one column")
  x
}

.kogumo_as_target <- function(y, n) {
  if (is.data.frame(y) || is.matrix(y)) {
    if (ncol(y) != 1L) stop("y must be a numeric vector")
    y <- y[, 1L]
  }
  y <- as.numeric(y)
  if (length(y) != n) stop("x and y length mismatch")
  if (any(!is.finite(y))) stop("y must be finite")
  y
}

# Align an unlabeled matrix to the labeled feature columns by name
# when both are named.
.kogumo_align_columns <- function(x_unlabeled, feature_names) {
  if (!is.null(feature_names) && !is.null(colnames(x_unlabeled))) {
    missing <- setdiff(feature_names, colnames(x_unlabeled))
    if (length(missing) > 0L) {
      stop("x_unlabeled is missing columns: ",
           paste(missing, collapse = ", "))
    }
    x_unlabeled <- x_unlabeled[, feature_names, drop = FALSE]
  }
  if (!is.null(feature_names) &&
      ncol(x_unlabeled) != length(feature_names)) {
    stop("x_unlabeled must have the same columns as x")
  }
  x_unlabeled
}

# One differentiable forward pass on a prepared batch. x_all holds
# context rows first, then query rows, already recipe-transformed;
# y_context is the transformed context target. Returns the
# [n_query, 99] quantile tensor in transformed target space.
.kogumo_batch_quantiles <- function(model, x_tensor, y_tensor) {
  model(x_tensor, y_tensor)$squeeze(1L)
}

# Fit the 1-estimator recipe on the sampled context and transform
# context and query. The same prepared batch feeds student and
# teacher, which is what makes their quantiles comparable.
.kogumo_prepare_batch <- function(x_context, y_context, x_query) {
  recipe <- .kogumo_recipe_fit(x_context, y_context, 1L)
  if (length(recipe$kept) < 1L) {
    stop("all features are constant in the sampled context; ",
         "cannot fine-tune")
  }
  x_ctx <- .kogumo_recipe_transform(recipe, x_context, 1L)
  x_q <- .kogumo_recipe_transform(recipe, x_query, 1L)
  y_ctx <- .kogumo_target_transform(recipe, y_context, 1L)
  list(
    recipe = recipe,
    x_tensor = torch::torch_tensor(rbind(x_ctx, x_q),
                                   dtype = torch::torch_float())$unsqueeze(1L),
    y_tensor = torch::torch_tensor(y_ctx,
                                   dtype = torch::torch_float())$unsqueeze(1L)
  )
}

# One optimizer step. y_query is the raw query target for labeled
# batches, or NULL for unlabeled (distillation-only) batches, where
# the loss is distill_alpha * MSE against the teacher.
.kogumo_finetune_step <- function(model, teacher_model, optimizer,
                                  x_context, y_context, x_query,
                                  y_query, loss_type, distill_alpha,
                                  levels) {
  batch <- .kogumo_prepare_batch(x_context, y_context, x_query)
  out <- .kogumo_batch_quantiles(model, batch$x_tensor, batch$y_tensor)
  loss <- NULL
  if (!is.null(y_query)) {
    y_q <- .kogumo_target_transform(batch$recipe, y_query, 1L)
    y_q_tensor <- torch::torch_tensor(y_q, dtype = torch::torch_float())
    if (loss_type == "mse") {
      loss <- (out$mean(dim = 2L) - y_q_tensor)$pow(2)$mean()
    } else {
      diff <- y_q_tensor$unsqueeze(2L) - out
      loss <- torch::torch_maximum(levels * diff,
                                   (levels - 1) * diff)$mean()
    }
  }
  if (!is.null(teacher_model)) {
    teacher_out <- torch::with_no_grad(
      .kogumo_batch_quantiles(teacher_model, batch$x_tensor,
                              batch$y_tensor)
    )
    distill <- (out - teacher_out$detach())$pow(2)$mean()
    loss <- if (is.null(loss)) {
      distill_alpha * distill
    } else {
      loss + distill_alpha * distill
    }
  }
  optimizer$zero_grad()
  loss$backward()
  torch::nn_utils_clip_grad_norm_(
    unname(model$named_parameters()), 1.0)
  optimizer$step()
  invisible(as.numeric(loss$detach()$cpu()))
}

# Validation RMSE and pinball through the ordinary predict path:
# context is the
# full training pool, query is the validation split. The validation
# recipe is fit once on the training pool and reused for every
# evaluation. Python refits its recipe inside each evaluation call
# (advancing generator), which makes epoch metrics incomparable:
# measured on zepto, the same weights scored 0.343 to 0.367 across
# recipe redraws at 2 estimators, swamping the improvement from a
# few optimizer steps and turning checkpoint selection into a
# lottery the initial weights often win. A fixed validation recipe
# keeps best-val selection meaningful; training batches still refit
# their 1-estimator recipe per batch, as in Python.
.kogumo_val_metrics <- function(object, x_train, y_train, x_val, y_val,
                                val_recipe) {
  val_object <- object
  val_object$terms <- NULL
  val_object$x_context <- x_train
  val_object$y_context <- y_train
  val_object$feature_names <- colnames(x_train)
  val_object$num_estimators <- length(val_recipe$estimators)
  val_object$recipe <- val_recipe
  object$model$eval()
  quantiles <- predict(val_object, new_data = x_val, type = "quantile")
  levels <- seq(0.01, 0.99, by = 0.01)
  diff <- y_val - quantiles
  pinball <- mean(pmax(sweep(diff, 2L, levels, `*`),
                       sweep(diff, 2L, levels - 1, `*`)))
  list(rmse = sqrt(mean((rowMeans(quantiles) - y_val)^2)),
       pinball = pinball)
}

.kogumo_val_rmse <- function(object, x_train, y_train, x_val, y_val,
                             val_recipe) {
  .kogumo_val_metrics(object, x_train, y_train, x_val, y_val,
                      val_recipe)$rmse
}

#' Fine-tune a kogumo model on one labeled dataset
#'
#' Per-dataset fine-tuning of a pretrained checkpoint, mirroring
#' `finetune()` in the Python package. A validation split is carved
#' from the pooled labeled data, (context, query) batches are
#' repeatedly resampled from the rest, and training runs through the
#' model's own inference recipe (1 estimator per batch, refit on the
#' sampled context) with pinball loss over the 99 quantile levels in
#' transformed target space. The weights with the best validation
#' metric (`val_metric`, pinball by default; RMSE selection can
#' improve point error while quantile quality worsens) are restored
#' at the end, so the result is never worse on the
#' validation split than the starting checkpoint. Weights are updated
#' in place in the model's module; the returned object carries the
#' fine-tuning data as its context, a recipe refit on that data, and
#' a `finetune_history` list.
#'
#' @param object A `kogumo_fit` object from `kogumo_use()` or
#'   `kogumo_fit()`.
#' @param x Data frame or matrix of numeric features. Defaults to the
#'   object's stored context, so formula-fitted objects work as-is.
#' @param y Numeric response vector. Defaults to the stored context
#'   response.
#' @param epochs Number of epochs. Validation metrics are recorded before
#'   training and after each epoch, so the history has `epochs + 1`
#'   entries.
#' @param iters_per_epoch Optimizer steps per epoch on labeled
#'   batches.
#' @param lr AdamW learning rate. Default `1e-5` for single-table
#'   fine-tuning, raised from `1e-6` after package experiments showed
#'   `1e-6` is far too gentle to move the checkpoint. Strong-dose
#'   single-table tuning is untested and can hurt; the validated
#'   strong dose (`lr = 1e-4`, 450 steps) is for many-table diet
#'   training, see `kogumo_diet()`. LoRA usually wants a higher rate,
#'   for example `1e-3`.
#' @param train_size Rows resampled per iteration, capped by the
#'   training pool size.
#' @param context_frac Fraction of each sampled batch used as context;
#'   the rest is the query set the loss is computed on.
#' @param val_frac Fraction of rows held out for validation-based
#'   checkpoint selection.
#' @param val_estimators Estimators used for each validation metric
#'   evaluation through the predict path. The validation recipe is
#'   fit once on the training pool and reused every epoch, so epoch
#'   metrics are comparable.
#' @param freeze Which parameters train: `"none"` all parameters,
#'   `"head"` the output head plus final norm and ICL `y_lin`,
#'   `"icl"` the in-context transformer stack plus head, `"lora"`
#'   low-rank deltas on the ICL MLP linear layers plus the full head,
#'   merged back into the base weights on return.
#' @param weight_decay AdamW weight decay.
#' @param seed Seed for the validation split, batch resampling,
#'   recipe randomization, and LoRA initialization. The returned
#'   object's recipe is refit under this seed, so reloading saved
#'   weights with `kogumo_use(x, y, seed = seed)` on the same data
#'   reproduces identical predictions.
#' @param lora_rank LoRA rank, for `freeze = "lora"`.
#' @param lora_alpha LoRA scaling numerator; the delta is scaled by
#'   `lora_alpha / lora_rank`.
#' @param loss_type `"pinball"` over all 99 quantile levels, or
#'   `"mse"` on the quantile mean.
#' @param val_metric Validation metric for checkpoint selection:
#'   `"pinball"` (default) or `"rmse"`. Both are recorded in the
#'   history either way.
#' @param teacher Optional `kogumo_fit` object, typically a larger
#'   tier, used as a frozen distillation teacher. The teacher is
#'   evaluated on the same sampled batches under the same batch
#'   recipe and context as the student (its own stored context and
#'   recipe are not used), and `distill_alpha * MSE` between student
#'   and teacher quantiles in transformed target space is added to
#'   the loss.
#' @param distill_alpha Weight of the distillation MSE term.
#' @param x_unlabeled Optional data frame or matrix of unlabeled rows
#'   for semi-supervised distillation. Requires `teacher`: the
#'   teacher labels unlabeled query rows given labeled context, and
#'   the student trains on those batches with distillation loss only.
#' @param unlabeled_iters_per_epoch Unlabeled batches per epoch.
#'   Defaults to `iters_per_epoch`.
#' @return The updated `kogumo_fit` object, with fine-tuned weights,
#'   refreshed context and recipe, and `finetune_history`, a list with
#'   per-epoch `val_rmse` and `val_pinball` (including pre-training
#'   values), the selected `val_metric` and its best value, and the
#'   `config` used.
#' @importFrom stats predict
#' @export
kogumo_finetune <- function(object, x = NULL, y = NULL,
                            epochs = 75, iters_per_epoch = 10,
                            lr = 1e-5, train_size = 10000,
                            context_frac = 0.8, val_frac = 0.2,
                            val_estimators = 4,
                            freeze = c("none", "head", "icl", "lora"),
                            weight_decay = 0, seed = 0,
                            lora_rank = 4, lora_alpha = 8,
                            loss_type = c("pinball", "mse"),
                            val_metric = c("pinball", "rmse"),
                            teacher = NULL, distill_alpha = 1,
                            x_unlabeled = NULL,
                            unlabeled_iters_per_epoch = NULL) {
  if (!inherits(object, "kogumo_fit") || is.null(object$model)) {
    stop("object must be a kogumo_fit object")
  }
  freeze <- match.arg(freeze)
  loss_type <- match.arg(loss_type)
  val_metric <- match.arg(val_metric)
  if (!is.null(x_unlabeled) && is.null(teacher)) {
    stop("x_unlabeled requires a distillation teacher")
  }
  teacher_model <- NULL
  if (!is.null(teacher)) {
    if (!inherits(teacher, "kogumo_fit") || is.null(teacher$model)) {
      stop("teacher must be a kogumo_fit object")
    }
    if (identical(teacher$model, object$model)) {
      stop("teacher must be a different model than the student")
    }
    teacher_model <- teacher$model
  }
  supplied_xy <- !is.null(x) || !is.null(y)
  if (supplied_xy && (is.null(x) || is.null(y))) {
    stop("x and y must be supplied together")
  }
  if (!supplied_xy) {
    x <- object$x_context
    y <- object$y_context
  }
  x_mat <- .kogumo_as_feature_matrix(x, "x")
  y_vec <- .kogumo_as_target(y, nrow(x_mat))
  feature_names <- colnames(x_mat)
  x_unl <- NULL
  if (!is.null(x_unlabeled)) {
    x_unl <- .kogumo_align_columns(
      .kogumo_as_feature_matrix(x_unlabeled, "x_unlabeled"),
      feature_names)
    if (nrow(x_unl) < 1L) stop("x_unlabeled has no rows")
  }

  check_count <- function(value, arg, min) {
    if (length(value) != 1L || !is.finite(value) ||
        value != round(value) || value < min) {
      stop(arg, " must be a single integer >= ", min)
    }
    as.integer(value)
  }
  check_positive <- function(value, arg, allow_zero = FALSE) {
    bound <- if (allow_zero) value < 0 else value <= 0
    if (length(value) != 1L || !is.finite(value) || bound) {
      stop(arg, " must be a single ",
           if (allow_zero) "non-negative" else "positive", " number")
    }
    as.numeric(value)
  }
  epochs <- check_count(epochs, "epochs", 0L)
  iters_per_epoch <- check_count(iters_per_epoch, "iters_per_epoch", 1L)
  val_estimators <- check_count(val_estimators, "val_estimators", 1L)
  train_size <- check_count(train_size, "train_size", 2L)
  lora_rank <- check_count(lora_rank, "lora_rank", 1L)
  lr <- check_positive(lr, "lr")
  lora_alpha <- check_positive(lora_alpha, "lora_alpha")
  weight_decay <- check_positive(weight_decay, "weight_decay",
                                 allow_zero = TRUE)
  distill_alpha <- check_positive(distill_alpha, "distill_alpha",
                                  allow_zero = TRUE)
  if (length(context_frac) != 1L || !is.finite(context_frac) ||
      context_frac <= 0 || context_frac >= 1) {
    stop("context_frac must be between 0 and 1, exclusive")
  }
  if (length(val_frac) != 1L || !is.finite(val_frac) ||
      val_frac <= 0 || val_frac >= 1) {
    stop("val_frac must be between 0 and 1, exclusive")
  }
  if (length(seed) != 1L || !is.finite(seed)) {
    stop("seed must be a single finite number")
  }
  seed <- as.integer(seed)
  if (is.null(unlabeled_iters_per_epoch)) {
    unlabeled_iters_per_epoch <- iters_per_epoch
  }
  unlabeled_iters_per_epoch <- check_count(
    unlabeled_iters_per_epoch, "unlabeled_iters_per_epoch", 0L)

  n <- nrow(x_mat)
  set.seed(seed)
  torch::torch_manual_seed(seed)
  perm <- sample.int(n)
  n_val <- as.integer(val_frac * n)
  if (n_val < 1L || n - n_val < 2L) {
    stop("val_frac=", val_frac, " on n=", n,
         " rows leaves no usable split; adjust val_frac/pool size")
  }
  val_idx <- perm[seq_len(n_val)]
  train_idx <- perm[(n_val + 1L):n]
  x_train <- x_mat[train_idx, , drop = FALSE]
  y_train <- y_vec[train_idx]
  x_val <- x_mat[val_idx, , drop = FALSE]
  y_val <- y_vec[val_idx]
  n_train <- length(train_idx)
  epoch_size <- min(train_size, n_train)
  n_context <- as.integer(context_frac * epoch_size)
  if (n_context < 1L || epoch_size - n_context < 1L) {
    stop("context_frac splits the sampled rows into an empty ",
         "context/query; pick 0 < context_frac < 1")
  }
  n_query <- epoch_size - n_context

  model <- object$model
  student_original_rg <- .kogumo_requires_grad(model)
  teacher_original_rg <- NULL
  if (!is.null(teacher_model)) {
    teacher_original_rg <- .kogumo_requires_grad(teacher_model)
    .kogumo_set_requires_grad(teacher_model, character(0L))
    teacher_model$eval()
  }
  wrapped <- list()
  finished <- FALSE
  on.exit({
    if (!finished) {
      tryCatch(.kogumo_merge_lora(wrapped), error = function(e) NULL)
      tryCatch(.kogumo_restore_requires_grad(model,
                                             student_original_rg),
               error = function(e) NULL)
      if (!is.null(teacher_model)) {
        tryCatch(.kogumo_restore_requires_grad(teacher_model,
                                               teacher_original_rg),
                 error = function(e) NULL)
      }
      tryCatch(model$eval(), error = function(e) NULL)
    }
  }, add = TRUE)

  if (freeze == "lora") {
    wrapped <- .kogumo_apply_lora(model, lora_rank, lora_alpha)
  }
  trainable <- .kogumo_trainable_names(
    names(model$named_parameters()), freeze)
  if (length(trainable) < 1L) {
    stop("freeze = \"", freeze, "\" selects no trainable parameters")
  }
  .kogumo_set_requires_grad(model, trainable)
  optimizer <- torch::optim_adamw(
    unname(model$named_parameters()[trainable]),
    lr = lr, weight_decay = weight_decay)
  levels <- torch::torch_tensor(seq(0.01, 0.99, by = 0.01),
                                dtype = torch::torch_float())

  val_recipe <- .kogumo_recipe_fit(x_train, y_train, val_estimators)
  initial <- .kogumo_val_metrics(object, x_train, y_train, x_val, y_val,
                                 val_recipe)
  best <- initial[[val_metric]]
  best_metrics <- initial
  val_rmse <- initial$rmse
  val_pinball <- initial$pinball
  best_state <- .kogumo_snapshot_state(model)

  for (epoch in seq_len(epochs)) {
    model$train()
    for (iter in seq_len(iters_per_epoch)) {
      row <- sample.int(n_train, epoch_size)
      ctx <- row[seq_len(n_context)]
      qry <- row[(n_context + 1L):epoch_size]
      .kogumo_finetune_step(
        model, teacher_model, optimizer,
        x_train[ctx, , drop = FALSE], y_train[ctx],
        x_train[qry, , drop = FALSE], y_train[qry],
        loss_type, distill_alpha, levels)
    }
    if (!is.null(x_unl)) {
      for (iter in seq_len(unlabeled_iters_per_epoch)) {
        ctx <- sample.int(n_train, n_context)
        qry <- sample.int(nrow(x_unl), min(nrow(x_unl), n_query))
        .kogumo_finetune_step(
          model, teacher_model, optimizer,
          x_train[ctx, , drop = FALSE], y_train[ctx],
          x_unl[qry, , drop = FALSE], NULL,
          loss_type, distill_alpha, levels)
      }
    }
    metrics <- .kogumo_val_metrics(object, x_train, y_train, x_val,
                                   y_val, val_recipe)
    val_rmse <- c(val_rmse, metrics$rmse)
    val_pinball <- c(val_pinball, metrics$pinball)
    if (metrics[[val_metric]] < best) {
      best <- metrics[[val_metric]]
      best_metrics <- metrics
      best_state <- .kogumo_snapshot_state(model)
    }
    gc(verbose = FALSE)
  }

  .kogumo_restore_state(model, best_state)
  .kogumo_merge_lora(wrapped)
  wrapped <- list()
  .kogumo_restore_requires_grad(model, student_original_rg)
  if (!is.null(teacher_model)) {
    .kogumo_restore_requires_grad(teacher_model, teacher_original_rg)
    teacher_model$eval()
  }
  model$eval()

  updated <- object
  updated$x_context <- x_mat
  updated$y_context <- y_vec
  updated$feature_names <- feature_names
  if (supplied_xy && !identical(feature_names, object$feature_names)) {
    updated$terms <- NULL
  }
  # Refit the recipe on the fine-tuning data under the seed, so the
  # returned object is reproducible and a save/reload cycle with the
  # same data and seed predicts identically.
  set.seed(seed)
  updated$recipe <- .kogumo_recipe_fit(x_mat, y_vec,
                                       object$num_estimators)
  updated$finetune_history <- list(
    val_rmse = val_rmse,
    val_pinball = val_pinball,
    val_metric = val_metric,
    best_val_metric = best,
    best_val_rmse = best_metrics$rmse,
    best_val_pinball = best_metrics$pinball,
    config = list(
      epochs = epochs,
      iters_per_epoch = iters_per_epoch,
      lr = lr,
      train_size = train_size,
      context_frac = context_frac,
      val_frac = val_frac,
      val_estimators = val_estimators,
      freeze = freeze,
      weight_decay = weight_decay,
      seed = seed,
      lora_rank = lora_rank,
      lora_alpha = lora_alpha,
      loss_type = loss_type,
      val_metric = val_metric,
      distill_alpha = distill_alpha,
      unlabeled_iters_per_epoch = unlabeled_iters_per_epoch,
      n = n,
      n_train = n_train,
      n_val = n_val,
      epoch_size = epoch_size,
      n_context = n_context,
      n_query = n_query,
      teacher_tier = if (is.null(teacher)) NULL else teacher$tier,
      n_unlabeled = if (is.null(x_unl)) 0L else nrow(x_unl)
    )
  )
  finished <- TRUE
  updated
}

#' Save kogumo model weights as safetensors
#'
#' Writes the module state dict (parameter names exactly as in the
#' published checkpoints) to a safetensors file that can be loaded
#' back through the `weights_path` argument of `kogumo_use()`. Only
#' weights are saved; context and recipe come from the data passed to
#' `kogumo_use()` when reloading.
#'
#' @param object A `kogumo_fit` object.
#' @param path Destination safetensors file path. Parent directories
#'   are created if needed.
#' @return The path, invisibly.
#' @export
kogumo_save_weights <- function(object, path) {
  if (!inherits(object, "kogumo_fit") || is.null(object$model)) {
    stop("object must be a kogumo_fit object")
  }
  if (length(path) != 1L || !is.character(path) || !nzchar(path)) {
    stop("path must be a single file path")
  }
  parent <- dirname(path)
  if (nzchar(parent) && parent != ".") {
    dir.create(parent, recursive = TRUE, showWarnings = FALSE)
  }
  state <- .kogumo_snapshot_state(object$model)
  safetensors::safe_save_file(state, path)
  invisible(path)
}
