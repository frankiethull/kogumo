# SPDX-License-Identifier: Apache-2.0
# Experiment harness tests (offline, no weights). The shared fixture
# is byte-identical to the Python one; both languages must agree on
# the fingerprint, the best experiment, and the leaderboard text.

fixture_dir <- function() {
  path <- testthat::test_path("fixtures", "experiment_session")
  skip_if_not(dir.exists(path), "experiment fixture missing")
  path
}

test_that("fingerprint matches the shared fixture", {
  expect_equal(kogumo_split_fingerprint(c(101, 102, 103, 104)),
               "47bfe0d34ba510c8a641200c705ef441")
})

test_that("fixture leaderboard and best agree with Python", {
  dir <- fixture_dir()
  expected <- paste0(
    paste(readLines(file.path(dir, "leaderboard.md"), warn = FALSE),
          collapse = "\n"), "\n")
  expect_identical(kogumo_experiment_leaderboard(dir), expected)
  best <- kogumo_best_experiment(dir)
  expect_equal(best$name, "atto-hgb-boost")
  expect_equal(best$score, 57.9)
})

test_that("lane facts: best internal vs best external", {
  dir <- file.path(tempdir(), "kogumo-exp-lanes")
  on.exit(unlink(dir, recursive = TRUE), add = TRUE)
  dir.create(dir, recursive = TRUE)
  file.copy(list.files(fixture_dir(), full.names = TRUE), dir)
  facts <- kogumo_experiment_report(dir)
  expect_equal(facts$best_internal$name, "atto-hgb-boost")
  expect_equal(facts$best_external$name, "ridge-external")
  expect_equal(facts$improvement_external_vs_internal, -1.1,
               tolerance = 1e-9)
  # Fixture records predate mandatory verification.
  expect_equal(facts$n_unverified_fingerprint, 6)
  expect_equal(facts$baseline$name, "median-baseline")
})

test_that("lane facts: no external records is NULL", {
  dir <- file.path(tempdir(), "kogumo-exp-noext")
  on.exit(unlink(dir, recursive = TRUE), add = TRUE)
  session <- kogumo_experiment_session(
    dir, task = "regression", metric = "rmse",
    validation_ids = 1:3)
  fp <- kogumo_split_fingerprint(1:3)
  kogumo_record_experiment(session, "median-baseline",
                           kind = "baseline", score = 10,
                           fingerprint = fp)
  kogumo_record_experiment(session, "atto", kind = "tier",
                           score = 8, fingerprint = fp)
  facts <- kogumo_experiment_report(session)
  expect_equal(facts$best_internal$name, "atto")
  expect_null(facts$best_external)
  expect_null(facts$improvement_external_vs_internal)
})

test_that("session loop, steering, and report", {
  dir <- file.path(tempdir(), "kogumo-exp-test")
  on.exit(unlink(dir, recursive = TRUE), add = TRUE)
  session <- kogumo_experiment_session(
    dir, task = "classification", metric = "log_loss",
    validation_ids = c("a", "b", "c"), max_experiments = 3,
    steering = "user: costs are asymmetric")
  fp <- kogumo_split_fingerprint(c("a", "b", "c"))
  kogumo_record_experiment(session, "prior-baseline",
                           kind = "baseline", score = 0.69,
                           seconds = 0.1, fingerprint = fp)
  kogumo_record_experiment(session, "nano", kind = "tier",
                           score = 0.41, seconds = 9,
                           config = list(tier = "nano", seed = 0),
                           metrics = list(brier = 0.13),
                           fingerprint = fp)
  kogumo_add_steering(session, "user: try lookup features")
  facts <- kogumo_experiment_report(session)
  expect_equal(facts$best$name, "nano")
  expect_equal(facts$improvement_vs_baseline, 0.28,
               tolerance = 1e-9)
  expect_equal(facts$n_success, 2)
  expect_equal(facts$steering[[2]], "user: try lookup features")
  expect_true(file.exists(file.path(dir, "report_facts.json")))
  expect_true(file.exists(file.path(dir, "leaderboard.md")))
  # The Python mirror reads this log: same best by directory.
  expect_equal(kogumo_best_experiment(dir)$name, "nano")
})

test_that("record refusals: duplicate, split, budget", {
  dir <- file.path(tempdir(), "kogumo-exp-refuse")
  on.exit(unlink(dir, recursive = TRUE), add = TRUE)
  session <- kogumo_experiment_session(
    dir, task = "regression", metric = "rmse",
    validation_ids = 1:3, max_experiments = 2)
  fp <- kogumo_split_fingerprint(1:3)
  kogumo_record_experiment(session, "atto", kind = "tier",
                           score = 10, fingerprint = fp)
  expect_error(
    kogumo_record_experiment(session, "atto", kind = "tier",
                             score = 9, fingerprint = fp),
    "already recorded")
  expect_error(
    kogumo_record_experiment(
      session, "other-split", kind = "tier", score = 1,
      fingerprint = kogumo_split_fingerprint(c(9, 9, 9))),
    "fingerprint mismatch")
  expect_error(
    kogumo_record_experiment(session, "no-score", kind = "tier"),
    "finite score")
  kogumo_record_experiment(session, "failed-one", kind = "features",
                           status = "failed", note = "boom")
  expect_error(
    kogumo_record_experiment(session, "one-too-many", kind = "tier",
                             score = 1, fingerprint = fp),
    "budget exhausted")
  board <- kogumo_experiment_leaderboard(session)
  expect_true(grepl("failed-one", board, fixed = TRUE))
  expect_equal(kogumo_best_experiment(session)$name, "atto")
})

test_that("higher direction ranks descending", {
  dir <- file.path(tempdir(), "kogumo-exp-auc")
  on.exit(unlink(dir, recursive = TRUE), add = TRUE)
  session <- kogumo_experiment_session(
    dir, task = "classification", metric = "auc_ovr",
    direction = "higher",
    fingerprint = kogumo_split_fingerprint(1:2))
  fp <- kogumo_split_fingerprint(1:2)
  kogumo_record_experiment(session, "prior", kind = "baseline",
                           score = 0.5, fingerprint = fp)
  kogumo_record_experiment(session, "nano", kind = "tier",
                           score = 0.9, fingerprint = fp)
  facts <- kogumo_experiment_report(session)
  expect_equal(facts$best$name, "nano")
  expect_equal(facts$improvement_vs_baseline, 0.4,
               tolerance = 1e-9)
})

test_that("fingerprint is mandatory for success, failed unverified", {
  dir <- file.path(tempdir(), "kogumo-exp-fp")
  on.exit(unlink(dir, recursive = TRUE), add = TRUE)
  session <- kogumo_experiment_session(
    dir, task = "regression", metric = "rmse",
    validation_ids = 1:3)
  expect_error(
    kogumo_record_experiment(session, "atto", kind = "tier",
                             score = 8),
    "needs fingerprint")
  fp <- kogumo_split_fingerprint(1:3)
  record <- kogumo_record_experiment(session, "atto", kind = "tier",
                                     score = 8, fingerprint = fp)
  expect_identical(record$split_fingerprint, fp)
  expect_true(record$fingerprint_verified)
  failed <- kogumo_record_experiment(session, "broken",
                                     kind = "features",
                                     status = "failed",
                                     note = "boom")
  expect_null(failed$split_fingerprint)
  expect_false(failed$fingerprint_verified)
  # The written log round-trips through the JSON parser.
  facts <- kogumo_experiment_report(session)
  expect_equal(facts$n_unverified_fingerprint, 1)
  expect_equal(facts$n_failed, 1)
})

test_that("tie flag only on rank one, tied marker after", {
  dir <- file.path(tempdir(), "kogumo-exp-tie")
  on.exit(unlink(dir, recursive = TRUE), add = TRUE)
  session <- kogumo_experiment_session(
    dir, task = "regression", metric = "rmse",
    validation_ids = 1:3)
  fp <- kogumo_split_fingerprint(1:3)
  kogumo_record_experiment(session, "first", kind = "tier",
                           score = 8, fingerprint = fp)
  kogumo_record_experiment(session, "second", kind = "tier",
                           score = 8, fingerprint = fp)
  kogumo_record_experiment(session, "third", kind = "tier",
                           score = 9, fingerprint = fp)
  board <- kogumo_experiment_leaderboard(session)
  expect_true(grepl("| 1 | first | tier | 8.000000 |  | best |",
                    board, fixed = TRUE))
  expect_true(grepl("| 2 | second | tier | 8.000000 |  | tied |",
                    board, fixed = TRUE))
})
