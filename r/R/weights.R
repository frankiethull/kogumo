# SPDX-License-Identifier: Apache-2.0
# Safetensors weight download and cache helpers.
# Weights live in the Nanite-Labs Hugging Face repos as model.safetensors
# (converted from the Python model.pt; see TRANSLATION.md). Downloaded
# once, cached under tools::R_user_dir. No Python involved.
# Classification weights cache separately from regression weights of
# the same tier; nano classification is pinned to a published
# revision, atto classification is not published yet.

.kogumo_cache_dir <- function() {
  dir <- tools::R_user_dir("kogumo", which = "cache")
  dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  dir
}

.kogumo_weights_path <- function(tier, task = "regression") {
  if (task == "classification") {
    file.path(.kogumo_cache_dir(),
              sprintf("kogumo-%s-classification.safetensors", tier))
  } else {
    file.path(.kogumo_cache_dir(), sprintf("kogumo-%s.safetensors", tier))
  }
}

#' Are weights for a tier already cached locally?
#' @param tier One of `kogumo_tiers()`.
#' @param task `"regression"` or `"classification"`.
#' @return Logical scalar.
#' @export
kogumo_weights_available <- function(tier = "zepto",
                                     task = c("regression",
                                              "classification")) {
  tier <- match.arg(tier, kogumo_tiers())
  task <- match.arg(task)
  file.exists(.kogumo_weights_path(tier, task))
}

#' Download kogumo weights as safetensors from Hugging Face
#'
#' Classification downloads exist for nano only (pinned revision);
#' atto classification weights are in training and stop with a
#' plain message. Classification and regression weights cache in
#' separate files.
#' @param tier One of `kogumo_tiers()`.
#' @param overwrite Re-download even if cached.
#' @param task `"regression"` or `"classification"`.
#' @return Path to the cached safetensors file, invisibly.
#' @export
kogumo_download_weights <- function(tier = "zepto", overwrite = FALSE,
                                    task = c("regression",
                                             "classification")) {
  tier <- match.arg(tier, kogumo_tiers())
  task <- match.arg(task)
  cfg <- kogumo_config(tier)
  if (task == "classification" && !tier %in% cfg$cls_tiers) {
    stop("classification tiers are c(\"nano\", \"atto\"), got '",
         tier, "'")
  }
  if (task == "classification" && !cfg$classification_published) {
    stop("no published classification checkpoint for '", tier,
         "' yet (atto is in training; planned repo ",
         cfg$hf_classification_repo, " is a placeholder): pass ",
         "weights_path = <local safetensors> or use tier = \"nano\"")
  }
  dest <- .kogumo_weights_path(tier, task)
  if (file.exists(dest) && !overwrite) return(invisible(dest))
  repo <- if (task == "classification") {
    cfg$hf_classification_repo
  } else {
    cfg$hf_repo
  }
  revision <- if (task == "classification") {
    cfg$hf_classification_revision
  } else {
    "main"
  }
  url <- sprintf("https://huggingface.co/%s/resolve/%s/model.safetensors",
                 repo, revision)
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

# Load weights into a named list of torch tensors. Tensor names are
# the Python checkpoint state dict names; the R nn_module tree
# mirrors them exactly and loading verifies the name set.
.kogumo_load_weights <- function(tier, path = NULL,
                                 task = "regression") {
  if (is.null(path)) path <- kogumo_download_weights(tier, task = task)
  safetensors::safe_load_file(path, framework = "torch")
}
