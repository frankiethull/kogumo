# SPDX-License-Identifier: Apache-2.0
# Docs-facts tests, R side: bundled skill claims match shipped code.
# The full cross-language check lives in
# python/tests/test_docs_facts.py.

test_that("bundled skills exist with frontmatter", {
  root <- kogumo_skills_path()
  for (skill in c("kogumo-regression", "kogumo-classification",
                  "kogumo-experiments")) {
    path <- file.path(root, skill, "SKILL.md")
    expect_true(file.exists(path), info = skill)
    lines <- readLines(path, warn = FALSE)
    expect_equal(lines[1], "---")
    expect_true(any(grepl(paste0("^name: ", skill, "$"), lines)))
    expect_true(any(grepl("^description: .{80,}", lines)))
  }
})

test_that("tier and classification facts match config", {
  expect_equal(kogumo_tiers(),
               c("micro", "nano", "nano-v1.5", "pico", "femto", "atto", "zepto"))
  cfg <- kogumo_config("atto")
  expect_equal(cfg$num_quantiles, 99L)
  expect_equal(cfg$max_classes, 10L)
  expect_equal(cfg$cls_tiers, c("nano", "atto"))
  expect_true(kogumo_config("nano")$classification_published)
  expect_true(kogumo_config("atto")$classification_published)
  expect_identical(
    kogumo_config("atto")$hf_classification_revision,
    "fad75b175cde7a69b2775533055605abf9f3d50d")
  # Regression revisions are pinned for every tier, mirroring
  # Python HF_REVISIONS.
  expected_revisions <- c(
    micro = "19595291f1c447f54a47909b4115b6d1f111b110",
    nano = "89b3e69390dc0ab2a56d6f3000cd6a50ce9933b3",
    `nano-v1.5` = "64a6116546f515d3ed640e0423e3687e993b0d56",
    pico = "d66351fba8f9294ffc7533be38a245f021bb0193",
    femto = "3052052eea41102e09d11cce074c1bc2485a4806",
    atto = "43725c69beb4fdc325d7ddd0a6eaa498865cfc1c",
    zepto = "25b2114fcfa333e30c80b9aa09bc0ed00ce04702")
  for (tier in names(expected_revisions)) {
    expect_identical(kogumo_config(tier)$hf_revision,
                     unname(expected_revisions[tier]),
                     info = tier)
  }
  expect_identical(
    kogumo_config("atto")$hf_classification_repo,
    "Nanite-Labs/nanites-kogumo-atto-tabular-classification")
  skill <- paste(readLines(
    file.path(kogumo_skills_path(), "kogumo-experiments",
              "SKILL.md"), warn = FALSE), collapse = "\n")
  for (tier in kogumo_tiers()) {
    expect_true(grepl(tier, skill, fixed = TRUE), info = tier)
  }
  expect_true(grepl("99 quantiles", skill, fixed = TRUE))
  expect_true(grepl("2 to 10 labels", skill, fixed = TRUE))
})

test_that("experiment harness functions named in skill are exported", {
  skill <- paste(readLines(
    file.path(kogumo_skills_path(), "kogumo-experiments",
              "references", "recipes.md"), warn = FALSE),
    collapse = "\n")
  exported <- getNamespaceExports("kogumo")
  for (name in c("kogumo_experiment_session",
                 "kogumo_record_experiment",
                 "kogumo_split_fingerprint",
                 "kogumo_experiment_report",
                 "kogumo_experiment_leaderboard",
                 "kogumo_best_experiment",
                 "kogumo_install_skills")) {
    expect_true(name %in% exported, info = name)
  }
  expect_true(grepl("kogumo_experiment_session", skill,
                    fixed = TRUE))
})

test_that("bundled skills carry no stale atto-pending claims", {
  root <- kogumo_skills_path()
  files <- list.files(root, pattern = "\\.md$", recursive = TRUE,
                      full.names = TRUE)
  expect_gt(length(files), 0)
  text <- paste(vapply(files, function(f) {
    paste(readLines(f, warn = FALSE), collapse = "\n")
  }, character(1)), collapse = "\n")
  for (phrase in c("atto is in training", "atto pending",
                   "atto weights are unpublished",
                   "placeholder name")) {
    expect_false(grepl(phrase, text, fixed = TRUE), info = phrase)
  }
  expect_true(grepl(
    "Nanite-Labs/nanites-kogumo-atto-tabular-classification",
    text, fixed = TRUE))
})
