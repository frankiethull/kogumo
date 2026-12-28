# SPDX-License-Identifier: Apache-2.0
# Pure R torch translation of the sdm Kumo tabular backbone
# (_KumoTabular) as configured by kogumo: grouped Fourier cell
# embedding, interleaved induced column attention and row attention,
# ICL transformer, 99-quantile head (or 10-class head for the
# classification variant). Parameter names mirror the
# Python checkpoint state dict exactly so safetensors weights load by
# name. Inference only; no Python at runtime.

# RMSNorm with optional affine weight, eps default matches
# torch.nn.RMSNorm (finfo float32 eps) when eps is NULL.
kogumo_rms_norm <- torch::nn_module(
  "kogumo_rms_norm",
  initialize = function(channels, eps = NULL, affine = TRUE) {
    self$eps <- if (is.null(eps)) 1.1920929e-07 else eps
    if (affine) {
      self$weight <- torch::nn_parameter(torch::torch_ones(channels))
    }
  },
  forward = function(x) {
    variance <- x$pow(2)$mean(dim = -1L, keepdim = TRUE)
    out <- x * torch::torch_rsqrt(variance + self$eps)
    if (!is.null(self$weight)) out <- out * self$weight
    out
  }
)

# Rotary embedding, split_half layout, theta 100000. inv_freq is a
# stored parameter in the checkpoint (shared across row blocks).
kogumo_rope <- torch::nn_module(
  "kogumo_rope",
  initialize = function(channels) {
    self$channels <- channels
    arange <- torch::torch_arange(0L, channels - 1L, step = 2L,
                                  dtype = torch::torch_float())
    inv_freq <- 1.0 / (100000^(arange / channels))
    self$inv_freq <- torch::nn_parameter(inv_freq, requires_grad = FALSE)
  },
  forward = function(x) {
    # x: [B, S, H, C]
    pos <- torch::torch_arange(0L, x$size(2L) - 1L,
                               dtype = torch::torch_float(),
                               device = x$device)
    freq <- pos$unsqueeze(2L) * self$inv_freq$unsqueeze(1L)  # [S, C/2]
    sin <- freq$sin()$unsqueeze(2L)$unsqueeze(1L)  # [1, S, 1, C/2]
    cos <- freq$cos()$unsqueeze(2L)$unsqueeze(1L)
    half <- x$size(4L) %/% 2L
    x1 <- x[.., 1:half]
    x2 <- x[.., (half + 1L):x$size(4L)]
    torch::torch_cat(list(x1 * cos - x2 * sin, x2 * cos + x1 * sin),
                     dim = -1L)
  }
)

# Head transform: optional RoPE then per-head RMSNorm (eps 1e-6, no
# affine). Stored as a sequential in Python: query_transform.0 is
# RoPE when present, so inv_freq keys match.
kogumo_head_transform <- torch::nn_module(
  "kogumo_head_transform",
  initialize = function(head_dim, rope = FALSE) {
    self$has_rope <- rope
    if (rope) self$`0` <- kogumo_rope(head_dim)
  },
  forward = function(x) {
    if (self$has_rope) x <- self$`0`(x)
    variance <- x$pow(2)$mean(dim = -1L, keepdim = TRUE)
    x * torch::torch_rsqrt(variance + 1e-6)
  }
)

# LogScale query scaling: q * head_scale * log(max(key_len, 1)).
kogumo_log_scale <- torch::nn_module(
  "kogumo_log_scale",
  initialize = function(num_heads) {
    self$head_scale <- torch::nn_parameter(torch::torch_rand(num_heads))
    self$gated <- FALSE
  },
  forward = function(query, key_len) {
    scale <- log(max(key_len, 1)) *
      self$head_scale$view(c(1L, 1L, -1L, 1L))
    query * scale
  }
)

# GatedLogScale: LogScale times (1 + tanh(gate(q))).
kogumo_gated_log_scale <- torch::nn_module(
  "kogumo_gated_log_scale",
  initialize = function(channels, num_heads, hidden_channels = 64L) {
    self$head_scale <- torch::nn_parameter(torch::torch_rand(num_heads))
    self$gate <- torch::nn_sequential(
      torch::nn_linear(channels, hidden_channels),
      torch::nn_gelu(),
      torch::nn_linear(hidden_channels, channels)
    )
  },
  forward = function(query, key_len) {
    scale <- log(max(key_len, 1)) *
      self$head_scale$view(c(1L, 1L, -1L, 1L))
    gate <- self$gate(query)
    query * scale * (1 + gate$tanh())
  }
)

# Attention with fused qkv projection, matching sdm.nn.Attention.
# query: [B, Q, C], key_value: [B, KV, C] or NULL for self-attention.
kogumo_attention <- torch::nn_module(
  "kogumo_attention",
  initialize = function(channels, num_heads, query_scaling = NULL,
                        rope = FALSE) {
    self$channels <- channels
    self$num_heads <- num_heads
    self$head_dim <- channels %/% num_heads
    self$qkv_lin <- torch::nn_linear(channels, 3L * channels)
    self$out_lin <- torch::nn_linear(channels, channels)
    self$query_transform <- kogumo_head_transform(self$head_dim, rope)
    self$key_transform <- kogumo_head_transform(self$head_dim, rope)
    if (!is.null(query_scaling)) self$query_scaling <- query_scaling
  },
  forward = function(query, key_value = NULL) {
    channels <- self$channels
    if (is.null(key_value)) key_value <- query
    q <- torch::nnf_linear(
      query,
      self$qkv_lin$weight[1:channels, ],
      self$qkv_lin$bias[1:channels]
    )
    kv <- torch::nnf_linear(
      key_value,
      self$qkv_lin$weight[(channels + 1L):(3L * channels), ],
      self$qkv_lin$bias[(channels + 1L):(3L * channels)]
    )
    k <- kv[.., 1:channels]
    v <- kv[.., (channels + 1L):(2L * channels)]
    b <- query$size(1L)
    q <- q$view(c(b, -1L, self$num_heads, self$head_dim))
    k <- k$view(c(b, -1L, self$num_heads, self$head_dim))
    v <- v$view(c(b, -1L, self$num_heads, self$head_dim))
    q <- self$query_transform(q)
    k <- self$key_transform(k)
    if (!is.null(self$query_scaling)) {
      q <- self$query_scaling(q, key_len = key_value$size(2L))
    }
    # SDPA with default scale 1/sqrt(head_dim), no mask.
    q <- q$transpose(2L, 3L)  # [B, H, Q, D]
    k <- k$transpose(2L, 3L)
    v <- v$transpose(2L, 3L)
    # Chunk over query rows to bound attention memory at large
    # context lengths (8192+ rows).
    q_len <- q$size(3L)
    chunk <- max(1L, as.integer(2^24 %/% max(k$size(3L), 1L)))
    if (q_len <= chunk) {
      attn <- torch::torch_matmul(q, k$transpose(3L, 4L)) /
        sqrt(self$head_dim)
      attn <- torch::nnf_softmax(attn, dim = -1L)
      out <- torch::torch_matmul(attn, v)  # [B, H, Q, D]
    } else {
      pieces <- list()
      for (start in seq(1L, q_len, by = chunk)) {
        end <- min(start + chunk - 1L, q_len)
        attn <- torch::torch_matmul(
          q[, , start:end, ], k$transpose(3L, 4L)) /
          sqrt(self$head_dim)
        attn <- torch::nnf_softmax(attn, dim = -1L)
        pieces[[length(pieces) + 1L]] <- torch::torch_matmul(attn, v)
      }
      out <- torch::torch_cat(pieces, dim = 3L)
    }
    out <- out$transpose(2L, 3L)$reshape(c(b, -1L, channels))
    self$out_lin(out)
  }
)

# Transformer block: pre-norm attention residual, then MLP residual.
# mlp is Sequential(RMSNorm, Linear, GELU, Linear) with keys
# mlp.0.weight, mlp.1.*, mlp.3.* as in the checkpoint.
kogumo_block <- torch::nn_module(
  "kogumo_block",
  initialize = function(channels, num_heads, query_scaling = NULL,
                        rope = FALSE) {
    self$mlp <- torch::nn_sequential(
      kogumo_rms_norm(channels),
      torch::nn_linear(channels, 2L * channels),
      torch::nn_gelu(),
      torch::nn_linear(2L * channels, channels)
    )
    self$query_norm <- kogumo_rms_norm(channels)
    self$key_value_norm <- kogumo_rms_norm(channels)
    self$attn <- kogumo_attention(channels, num_heads, query_scaling,
                                  rope)
  },
  forward = function(query, key_value = NULL) {
    if (is.null(key_value)) key_value <- query
    attn_out <- self$attn(self$query_norm(query),
                          self$key_value_norm(key_value))
    out <- query + attn_out
    out + self$mlp(out)
  }
)

# Induced set block: inducing points attend to key_value context,
# then queries attend to the induced summary.
kogumo_induced_block <- torch::nn_module(
  "kogumo_induced_block",
  initialize = function(channels, num_heads, num_inducing_points) {
    self$inducing_block <- kogumo_block(
      channels, num_heads,
      query_scaling = kogumo_log_scale(num_heads)
    )
    self$output_block <- kogumo_block(channels, num_heads,
                                      query_scaling = NULL)
    self$inducing_points <- torch::nn_parameter(
      torch::torch_randn(num_inducing_points, channels) * 0.02
    )
  },
  forward = function(query, key_value) {
    b <- query$size(1L)
    points <- self$inducing_points$unsqueeze(1L)$expand(
      c(b, self$inducing_points$size(1L), self$inducing_points$size(2L))
    )
    summary <- self$inducing_block(points, key_value)
    self$output_block(query, summary)
  }
)

# Grouped Fourier cell embedding. x: [B, R, C] with NaN for missing.
# categorical_mask: logical vector length C. Returns [B, R, C, D].
kogumo_cell_embedding <- torch::nn_module(
  "kogumo_cell_embedding",
  initialize = function(channels, group_size, num_frequencies) {
    self$channels <- channels
    self$group_size <- group_size
    self$num_frequencies <- num_frequencies
    self$num_freq <- torch::nn_parameter(
      torch::torch_randn(group_size, num_frequencies))
    self$cat_freq <- torch::nn_parameter(
      torch::torch_randn(group_size, num_frequencies))
    self$num_lin <- torch::nn_linear(2L * num_frequencies, channels)
    self$cat_lin <- torch::nn_linear(2L * num_frequencies, channels)
    self$nan_lin <- torch::nn_linear(group_size, channels, bias = FALSE)
  },
  forward = function(x, categorical_mask, n_context) {
    # Impute missing with context column means (0 if all missing).
    context <- x[, 1:n_context, ]
    observed <- torch::torch_where(
      context$isnan(), torch::torch_zeros_like(context), context)
    counts <- torch::torch_where(
      context$isnan(), torch::torch_zeros_like(context),
      torch::torch_ones_like(context))$sum(dim = 2L, keepdim = TRUE)
    impute_mean <- observed$sum(dim = 2L, keepdim = TRUE) /
      counts$clamp(min = 1)
    impute_mean <- torch::torch_where(
      counts == 0, torch::torch_zeros_like(impute_mean), impute_mean)
    missing <- x$isnan()
    x_filled <- torch::torch_where(
      missing, impute_mean$expand_as(x), x)

    n_col <- x$size(3L)
    shifts <- 2^(0:(self$group_size - 1L)) - 1L  # 0, 1, 3 for G=3
    # Group index matrix [C, G], circular wrap.
    index <- outer(0:(n_col - 1L), shifts, `+`) %% n_col + 1L
    # Gather grouped values: [B, R, C, G]
    grouped <- x_filled[, , as.integer(t(index))]$view(
      c(x$size(1L), x$size(2L), n_col, self$group_size))
    grouped_missing <- missing[, , as.integer(t(index))]$view(
      c(x$size(1L), x$size(2L), n_col, self$group_size))$to(
        dtype = x$dtype)

    # Frequencies per column and group position: [C, G, F]
    cat_mask_grouped <- matrix(categorical_mask[as.integer(index)],
                               nrow = n_col)
    freq <- torch::torch_where(
      torch::torch_tensor(cat_mask_grouped)$unsqueeze(3L),
      self$cat_freq$unsqueeze(1L)$expand(
        c(n_col, self$group_size, self$num_frequencies)),
      self$num_freq$unsqueeze(1L)$expand(
        c(n_col, self$group_size, self$num_frequencies))
    )
    # Fourier features: [B, R, C, G, 2F], sin then cos.
    angles <- grouped$unsqueeze(5L) * freq$unsqueeze(1L)$unsqueeze(1L)
    fourier <- torch::torch_cat(list(angles$sin(), angles$cos()),
                                dim = 5L)
    # Projection weights per column/group: [C, G, D, 2F]
    weight <- torch::torch_where(
      torch::torch_tensor(cat_mask_grouped)$unsqueeze(3L)$unsqueeze(4L),
      self$cat_lin$weight$unsqueeze(1L)$unsqueeze(1L)$expand(
        c(n_col, self$group_size, self$channels,
          2L * self$num_frequencies)),
      self$num_lin$weight$unsqueeze(1L)$unsqueeze(1L)$expand(
        c(n_col, self$group_size, self$channels,
          2L * self$num_frequencies))
    )
    bias <- torch::torch_where(
      torch::torch_tensor(cat_mask_grouped)$unsqueeze(3L),
      self$cat_lin$bias$unsqueeze(1L)$unsqueeze(1L)$expand(
        c(n_col, self$group_size, self$channels)),
      self$num_lin$bias$unsqueeze(1L)$unsqueeze(1L)$expand(
        c(n_col, self$group_size, self$channels))
    )$sum(dim = 2L)  # [C, D]
    # Contract G and 2F: fourier [B,R,C,G*2F], weight [C,D,G*2F]
    fourier_flat <- fourier$reshape(
      c(x$size(1L), x$size(2L), n_col,
        self$group_size * 2L * self$num_frequencies))
    weight_flat <- weight$permute(c(1L, 3L, 2L, 4L))$reshape(
      c(n_col, self$channels,
        self$group_size * 2L * self$num_frequencies))
    out <- torch::torch_einsum("brcg,cdg->brcd",
                               list(fourier_flat, weight_flat))
    out <- out + bias$unsqueeze(1L)$unsqueeze(1L)
    out + self$nan_lin(grouped_missing)
  }
)

# Row embedding: interleaved column and row blocks with readout
# tokens. x: [B, R, C], y: [B, R_context]. Returns [B, R, K*D].
kogumo_row_embedding <- torch::nn_module(
  "kogumo_row_embedding",
  initialize = function(cfg) {
    self$cfg <- cfg
    channels <- cfg$cell_channels
    self$cell_embedding <- kogumo_cell_embedding(
      channels, cfg$group_size, cfg$num_frequencies)
    if (!is.null(cfg$num_classes) && cfg$num_classes > 0L) {
      self$y_emb <- torch::nn_embedding(cfg$num_classes, channels)
    } else {
      self$y_lin <- torch::nn_linear(1L, channels, bias = FALSE)
    }
    self$readout_token <- torch::nn_parameter(
      torch::torch_randn(cfg$num_readout_tokens, channels) * 0.02)
    self$col_blocks <- torch::nn_module_list(lapply(
      seq_len(cfg$num_embedding_layers),
      function(i) kogumo_induced_block(channels,
                                       cfg$num_embedding_heads,
                                       cfg$num_inducing_points)
    ))
    self$row_blocks <- torch::nn_module_list(lapply(
      seq_len(cfg$num_embedding_layers),
      function(i) kogumo_block(
        channels, cfg$num_embedding_heads,
        query_scaling = kogumo_gated_log_scale(
          channels %/% cfg$num_embedding_heads,
          cfg$num_embedding_heads, 64L),
        rope = TRUE)
    ))
    self$norm <- kogumo_rms_norm(channels)
  },
  forward = function(x, y, categorical_mask) {
    cfg <- self$cfg
    b <- x$size(1L); r <- x$size(2L); n_col <- x$size(3L)
    r_train <- y$size(2L)
    k <- cfg$num_readout_tokens
    cells <- self$cell_embedding(x, categorical_mask, r_train)
    y_emb <- if (!is.null(self$y_emb)) {
      self$y_emb(y$to(dtype = torch::torch_long()))
    } else {
      self$y_lin(y$unsqueeze(3L))
    }  # [B, R_train, D]
    cells_context <- cells[, 1:r_train, , ] +
      y_emb$unsqueeze(3L)$expand_as(cells[, 1:r_train, , ])
    if (r > r_train) {
      cells <- torch::torch_cat(
        list(cells_context, cells[, (r_train + 1L):r, , ]), dim = 2L)
    } else {
      cells <- cells_context
    }
    # Tokens per row: [B, R, K + C, D]
    readout <- self$readout_token$unsqueeze(1L)$unsqueeze(1L)$expand(
      c(b, r, k, cfg$cell_channels))
    tokens <- torch::torch_cat(list(readout, cells), dim = 3L)
    n_layers <- cfg$num_embedding_layers
    for (i in seq_len(n_layers)) {
      # Column block: query cells [B*C, R, D], context [B*C, R_train, D]
      cell_tokens <- tokens[, , (k + 1L):(k + n_col), ]
      cell_tokens <- cell_tokens$permute(c(1L, 3L, 2L, 4L))$reshape(
        c(b * n_col, r, cfg$cell_channels))
      context_cells <- cell_tokens[, 1:r_train, ]
      updated <- self$col_blocks[[i]](cell_tokens, context_cells)
      updated <- updated$view(c(b, n_col, r, cfg$cell_channels))$permute(
        c(1L, 3L, 2L, 4L))
      tokens <- torch::torch_cat(
        list(tokens[, , 1:k, ], updated), dim = 3L)
      # Row block: per row attention over K + C tokens.
      flat <- tokens$reshape(c(b * r, k + n_col, cfg$cell_channels))
      if (i == n_layers) {
        out <- self$row_blocks[[i]](flat[, 1:k, ], flat)
        tokens <- out$view(c(b, r, k, cfg$cell_channels))
      } else {
        out <- self$row_blocks[[i]](flat, flat)
        tokens <- out$view(c(b, r, k + n_col, cfg$cell_channels))
      }
    }
    self$norm(tokens)$reshape(c(b, r, k * cfg$cell_channels))
  }
)

# ICL block: context rows are keys/values, all rows query except the
# last layer queries only query rows. Head: Linear, GELU, Linear.
kogumo_icl_block <- torch::nn_module(
  "kogumo_icl_block",
  initialize = function(cfg) {
    self$cfg <- cfg
    channels <- cfg$icl_channels
    if (!is.null(cfg$num_classes) && cfg$num_classes > 0L) {
      self$y_emb <- torch::nn_embedding(cfg$num_classes, channels)
    } else {
      self$y_lin <- torch::nn_linear(1L, channels, bias = FALSE)
    }
    self$layers <- torch::nn_module_list(lapply(
      seq_len(cfg$num_icl_layers),
      function(i) kogumo_block(
        channels, cfg$num_icl_heads,
        query_scaling = kogumo_log_scale(cfg$num_icl_heads))
    ))
    self$norm <- kogumo_rms_norm(channels)
    self$head <- torch::nn_sequential(
      torch::nn_linear(channels, 2L * channels),
      torch::nn_gelu(),
      torch::nn_linear(2L * channels,
                       if (!is.null(cfg$num_classes) &&
                           cfg$num_classes > 0L) {
                         cfg$num_classes
                       } else {
                         cfg$num_quantiles
                       })
    )
  },
  forward = function(x, y) {
    r_train <- y$size(2L)
    r <- x$size(2L)
    context <- x[, 1:r_train, ]
    if (!is.null(self$y_emb)) {
      context <- context +
        self$y_emb(y$to(dtype = torch::torch_long()))
    } else if (!is.null(self$y_lin)) {
      context <- context + self$y_lin(y$unsqueeze(3L))
    }
    if (r > r_train) {
      x <- torch::torch_cat(list(context, x[, (r_train + 1L):r, ]),
                            dim = 2L)
    } else {
      x <- context
    }
    n_layers <- self$cfg$num_icl_layers
    for (i in seq_len(n_layers)) {
      kv <- x[, 1:r_train, ]
      if (i == n_layers && r > r_train) {
        x <- self$layers[[i]](x[, (r_train + 1L):r, ], kv)
      } else {
        x <- self$layers[[i]](x, kv)
      }
    }
    self$head(self$norm(x))
  }
)

#' Full kogumo backbone as an R torch nn_module
#'
#' Mirrors the Python `_KumoTabular` module tree and checkpoint
#' parameter names. Forward takes preprocessed tensors: `x`
#' `[batch, rows, columns]` (context rows first, then query rows),
#' `y` `[batch, n_context]`, and a logical `categorical_mask` per
#' column. Returns `[batch, n_query, 99]` quantile predictions in
#' standardized target space.
#' @param tier One of `kogumo_tiers()`.
#' @param num_classes 0 for the regression quantile head, 10 for
#'   the classification head.
#' @return An nn_module.
#' @export
kogumo_model <- torch::nn_module(
  "kogumo_model",
  initialize = function(tier = "zepto", num_classes = 0L) {
    self$cfg <- kogumo_config(tier)
    self$cfg$num_classes <- as.integer(num_classes)
    cfg <- self$cfg
    self$row_embedding <- kogumo_row_embedding(cfg)
    if (cfg$cell_channels * cfg$num_readout_tokens != cfg$icl_channels) {
      self$row_project <- torch::nn_linear(
        cfg$cell_channels * cfg$num_readout_tokens, cfg$icl_channels)
    }
    self$icl_block <- kogumo_icl_block(cfg)
  },
  forward = function(x, y, categorical_mask = NULL) {
    if (is.null(categorical_mask)) {
      categorical_mask <- rep(FALSE, x$size(3L))
    }
    embedded <- self$row_embedding(x, y, categorical_mask)
    if (!is.null(self$row_project)) {
      embedded <- self$row_project(embedded)
    }
    self$icl_block(embedded, y)
  }
)

#' Kogumo classification backbone (10-class head) as an nn_module
#'
#' Same shrunk Kumo Tabular Small backbone as `kogumo_model()` with
#' the upstream 10-class head and class embedding. Binary is the
#' K = 2 special case; at most 10 labels. Nano classification
#' weights are published and download by default in
#' `kogumo_classifier_fit()`; atto weights come from a local
#' safetensors file until they publish.
#' @param tier `"nano"` or `"atto"`.
#' @return An nn_module.
#' @export
kogumo_classifier_model <- function(tier = "nano") {
  if (!tier %in% c("nano", "atto")) {
    stop("classification tiers are nano/atto, got ", tier)
  }
  kogumo_model(tier, num_classes = 10L)
}

# Load a named list of tensors (from safetensors) into a module by
# exact checkpoint name. Extra or missing names are an error.
.kogumo_load_state <- function(module, state) {
  params <- module$named_parameters()
  missing <- setdiff(names(params), names(state))
  extra <- setdiff(names(state), names(params))
  if (length(missing) > 0L || length(extra) > 0L) {
    stop("checkpoint name mismatch. Missing: ",
         paste(utils::head(missing, 5L), collapse = ", "),
         " Extra: ", paste(utils::head(extra, 5L), collapse = ", "))
  }
  torch::with_no_grad({
    for (name in names(params)) {
      tensor <- state[[name]]
      if (!identical(as.integer(params[[name]]$shape),
                     as.integer(tensor$shape))) {
        stop("shape mismatch for ", name)
      }
      params[[name]]$copy_(tensor)
    }
  })
  module$eval()
  invisible(module)
}
