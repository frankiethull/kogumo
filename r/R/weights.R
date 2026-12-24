# SPDX-License-Identifier: Apache-2.0
# Safetensors weight download and cache helpers.
# Weights live in the Nanite-Labs Hugging Face repos as model.safetensors
# (converted from the Python model.pt; see TRANSLATION.md). Downloaded
# once, cached under tools::R_user_dir. No Python involved.

.kogumo_cache_dir <- function() {
  dir <- tools::R_user_dir("kogumo", which = "cache")
  dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  dir
}

.kogumo_weights_path <- function(tier) {
  file.path(.kogumo_cache_dir(), sprintf("kogumo-%s.safetensors", tier))
}

#' Are weights for a tier already cached locally?
#' @param tier One of `kogumo_tiers()`.
#' @return Logical scalar.
#' @export
kogumo_weights_available <- function(tier = "zepto") {
  tier <- match.arg(tier, kogumo_tiers())
  file.exists(.kogumo_weights_path(tier))
}

#' Download kogumo weights as safetensors from Hugging Face
#'
#' @param tier One of `kogumo_tiers()`.
#' @param overwrite Re-download even if cached.
#' @return Path to the cached safetensors file, invisibly.
#' @export
kogumo_download_weights <- function(tier = "zepto", overwrite = FALSE) {
  tier <- match.arg(tier, kogumo_tiers())
  dest <- .kogumo_weights_path(tier)
  if (file.exists(dest) && !overwrite) return(invisible(dest))
  repo <- kogumo_config(tier)$hf_repo
  url <- sprintf("https://huggingface.co/%s/resolve/main/model.safetensors",
                 repo)
  status <- utils::download.file(url, destfile = dest, mode = "wb",
                                 quiet = TRUE)
  if (!identical(status, 0L) || !file.exists(dest)) {
    unlink(dest)
    stop("weight download failed for tier '", tier, "' from ", url,
         ". The safetensors conversion may not be published yet; ",
         "see TRANSLATION.md.")
  }
  invisible(dest)
}

# Load cached weights into a named list of torch tensors.
# TODO(translation): verify tensor name mapping against the converted
# checkpoint; Python state dict keys carry module prefixes that the R
# nn_module tree must mirror exactly. See TRANSLATION.md.
.kogumo_load_weights <- function(tier) {
  path <- kogumo_download_weights(tier)
  safetensors::safe_load_file(path)
}
