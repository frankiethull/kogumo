# SPDX-License-Identifier: Apache-2.0
# Tier configurations, translated from kogumo/config.py.
# Identity cell_channels * num_readout_tokens == icl_channels holds for
# every tier except pico (48*2=96 vs 128), which needs a row projection.

.kogumo_configs <- list(
  micro = list(cell_channels = 64L, num_embedding_layers = 3L,
               num_embedding_heads = 4L, num_inducing_points = 64L,
               group_size = 3L, num_frequencies = 16L,
               num_readout_tokens = 4L, icl_channels = 256L,
               num_icl_layers = 6L, num_icl_heads = 8L, params_m = 3.67),
  nano  = list(cell_channels = 64L, num_embedding_layers = 3L,
               num_embedding_heads = 4L, num_inducing_points = 64L,
               group_size = 3L, num_frequencies = 16L,
               num_readout_tokens = 3L, icl_channels = 192L,
               num_icl_layers = 6L, num_icl_heads = 6L, params_m = 2.22),
  `nano-v1.5` = list(cell_channels = 64L, num_embedding_layers = 3L,
               num_embedding_heads = 4L, num_inducing_points = 64L,
               group_size = 3L, num_frequencies = 16L,
               num_readout_tokens = 3L, icl_channels = 192L,
               num_icl_layers = 6L, num_icl_heads = 6L, params_m = 2.22),
  pico  = list(cell_channels = 48L, num_embedding_layers = 2L,
               num_embedding_heads = 4L, num_inducing_points = 48L,
               group_size = 3L, num_frequencies = 12L,
               num_readout_tokens = 2L, icl_channels = 128L,
               num_icl_layers = 4L, num_icl_heads = 4L, params_m = 0.72),
  femto = list(cell_channels = 32L, num_embedding_layers = 2L,
               num_embedding_heads = 2L, num_inducing_points = 32L,
               group_size = 3L, num_frequencies = 8L,
               num_readout_tokens = 3L, icl_channels = 96L,
               num_icl_layers = 4L, num_icl_heads = 4L, params_m = 0.40),
  atto  = list(cell_channels = 32L, num_embedding_layers = 3L,
               num_embedding_heads = 2L, num_inducing_points = 32L,
               group_size = 3L, num_frequencies = 8L,
               num_readout_tokens = 3L, icl_channels = 96L,
               num_icl_layers = 3L, num_icl_heads = 4L, params_m = 0.35),
  zepto = list(cell_channels = 32L, num_embedding_layers = 2L,
               num_embedding_heads = 2L, num_inducing_points = 16L,
               group_size = 3L, num_frequencies = 6L,
               num_readout_tokens = 2L, icl_channels = 64L,
               num_icl_layers = 3L, num_icl_heads = 4L, params_m = 0.18)
)

#' Kogumo tier names, largest to smallest
#' @return Character vector of tier names.
#' @export
kogumo_tiers <- function() names(.kogumo_configs)

#' Architecture configuration for one kogumo tier
#' @param tier One of `kogumo_tiers()`.
#' @return Named list of architecture hyperparameters.
#' @export
kogumo_config <- function(tier = "micro") {
  tier <- match.arg(tier, kogumo_tiers())
  cfg <- .kogumo_configs[[tier]]
  cfg$tier <- tier
  cfg$num_quantiles <- 99L
  cfg$num_classes <- 0L
  cfg$max_classes <- 10L
  cfg$cls_tiers <- c("nano", "atto")
  # Separate classification repos. Nano and atto are published at
  # the pinned revisions and download by default.
  cfg$hf_classification_repo <- if (tier %in% cfg$cls_tiers) {
    sprintf("Nanite-Labs/nanites-kogumo-%s-tabular-classification", tier)
  } else {
    NA_character_
  }
  cfg$hf_classification_revision <- switch(
    tier,
    nano = "f1d69d8a2162b9ded55a21c81706a005ace433a4",
    atto = "fad75b175cde7a69b2775533055605abf9f3d50d",
    NA_character_)
  cfg$classification_published <- tier %in% cfg$cls_tiers
  cfg$quantile_levels <- seq(0.01, 0.99, by = 0.01)
  cfg$hf_repo <- sprintf("Nanite-Labs/nanites-kogumo-%s-tabular", tier)
  # Regression checkpoints download at these pinned revisions,
  # mirroring Python HF_REVISIONS.
  cfg$hf_revision <- switch(
    tier,
    micro = "19595291f1c447f54a47909b4115b6d1f111b110",
    nano = "89b3e69390dc0ab2a56d6f3000cd6a50ce9933b3",
    `nano-v1.5` = "75051c943774bf9d87074ba5faac1d48c514ed72",
    pico = "d66351fba8f9294ffc7533be38a245f021bb0193",
    femto = "3052052eea41102e09d11cce074c1bc2485a4806",
    atto = "43725c69beb4fdc325d7ddd0a6eaa498865cfc1c",
    zepto = "25b2114fcfa333e30c80b9aa09bc0ed00ce04702")
  cfg
}

# Per-tier regression context caps, mirroring Python
# KogumoRegressor: zepto and atto were benchmarked at larger
# contexts than the other tiers.
.kogumo_context_cap <- function(tier, context_size = NULL) {
  if (!is.null(context_size)) {
    if (length(context_size) != 1L || !is.numeric(context_size) ||
        !is.finite(context_size) || context_size < 1 ||
        context_size != as.integer(context_size)) {
      stop("context_size must be a positive integer or NULL")
    }
    return(as.integer(context_size))
  }
  switch(tier, zepto = 8192L, atto = 16384L, `nano-v1.5` = 16384L, 4096L)
}
