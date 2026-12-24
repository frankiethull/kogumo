# SPDX-License-Identifier: Apache-2.0
# Torch nn_module skeleton mirroring sdm _KumoTabular
# (sdm/models/kumo/tabular/model.py, class _KumoTabular) and the kogumo
# wrapper (kogumo/model.py: 99-quantile head, recipe shrinkage).
#
# STATUS: skeleton only. Written against documented torch-for-R APIs
# on a machine without the torch R package installed. Untested against
# torch. Every incomplete piece is marked TODO(translation) and
# inventoried in TRANSLATION.md. Do not treat any of this as working
# inference yet.
#
# Architecture, per tier config:
#   grouped-Fourier cell embedding (group_size columns per group,
#     num_frequencies frequencies)
#   interleaved induced column-attention / row-attention encoder
#     (num_embedding_layers stages, num_inducing_points inducing
#     points, num_readout_tokens readout tokens)
#   row embedding width cell_channels * num_readout_tokens
#     == icl_channels, so no row projection
#   ICL transformer (num_icl_layers, num_icl_heads), length-aware
#     attention scaling
#   two-layer quantile head: Linear(ch, 2ch), GELU, Linear(2ch, 99)

# TODO(translation): cell embedding. sdm/models/kumo/tabular/
# cell_embedding.py (109 lines). Grouped Fourier features over groups
# of group_size columns, categorical mask handling, missing-value
# embedding. Parameter names must match the checkpoint exactly.
kogumo_cell_embedding <- torch::nn_module(
  "kogumo_cell_embedding",
  initialize = function(cfg) {
    self$cfg <- cfg
    # TODO(translation): parameters from cell_embedding.py
    stop("kogumo_cell_embedding is not translated yet; see TRANSLATION.md")
  },
  forward = function(x, categorical_mask) {
    stop("not translated yet")
  }
)

# TODO(translation): row embedding / interleaved encoder.
# sdm/models/kumo/tabular/row_embedding.py (377 lines) and block.py
# (102 lines). Induced set attention over columns, row attention,
# readout tokens, interleaving order is load-bearing (largest single
# architectural gain in the upstream ablation).
kogumo_row_embedding <- torch::nn_module(
  "kogumo_row_embedding",
  initialize = function(cfg) {
    self$cfg <- cfg
    stop("kogumo_row_embedding is not translated yet; see TRANSLATION.md")
  },
  forward = function(x, y, categorical_mask) {
    stop("not translated yet")
  }
)

# TODO(translation): ICL transformer block.
# sdm/models/kumo/tabular/icl.py (198 lines). Pre-norm blocks,
# length-aware query scaling (checkpoint keys were renamed
# .sdpa.query_scaling. to .query_scaling. in the Python loader;
# mirror whichever form the safetensors conversion emits), context
# masking so query rows cannot see each other.
kogumo_icl_block <- torch::nn_module(
  "kogumo_icl_block",
  initialize = function(cfg) {
    self$cfg <- cfg
    stop("kogumo_icl_block is not translated yet; see TRANSLATION.md")
  },
  forward = function(x, n_context) {
    stop("not translated yet")
  }
)

# Quantile head: Linear(ch, 2ch), GELU, Linear(2ch, 99).
# This piece is small and fully specified; still untested against
# torch on this machine.
kogumo_quantile_head <- torch::nn_module(
  "kogumo_quantile_head",
  initialize = function(channels, num_quantiles = 99L) {
    self$fc1 <- torch::nn_linear(channels, 2L * channels)
    self$fc2 <- torch::nn_linear(2L * channels, num_quantiles)
  },
  forward = function(x) {
    x |> self$fc1() |> torch::nnf_gelu() |> self$fc2()
  }
)

# Full model assembly.
# TODO(translation): wire cell embedding, row embedding, ICL stack,
# and head; load safetensors weights by exact name; implement the
# recipe preprocessing (RankGaussian, SelectColumns max 100,
# target Standardize + FlipSign, SortQuantiles, AverageEstimators
# trim 0.2) in R/recipe.R. Inventory in TRANSLATION.md.
kogumo_model <- torch::nn_module(
  "kogumo_model",
  initialize = function(tier = "zepto") {
    self$cfg <- kogumo_config(tier)
    stop("kogumo_model assembly is not translated yet; ",
         "see TRANSLATION.md")
  },
  forward = function(x_context, y_context, x_query) {
    stop("not translated yet")
  }
)
