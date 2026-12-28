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
               c("micro", "nano", "pico", "femto", "atto", "zepto"))
  cfg <- kogumo_config("atto")
  expect_equal(cfg$num_quantiles, 99L)
  expect_equal(cfg$max_classes, 10L)
  expect_equal(cfg$cls_tiers, c("nano", "atto"))
  expect_true(kogumo_config("nano")$classification_published)
  expect_false(kogumo_config("atto")$classification_published)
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
