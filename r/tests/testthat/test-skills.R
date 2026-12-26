# SPDX-License-Identifier: Apache-2.0
# Bundled agent skill tests (offline, no weights).

test_that("bundled skill exists with parseable frontmatter", {
  skill <- file.path(kogumo_skills_path(), "kogumo-regression",
                     "SKILL.md")
  expect_true(file.exists(skill))
  lines <- readLines(skill, warn = FALSE)
  expect_equal(lines[1], "---")
  closing <- which(lines == "---")[2]
  expect_false(is.na(closing))
  frontmatter <- lines[2:(closing - 1)]
  expect_true(any(grepl("^name: kogumo-regression$", frontmatter)))
  expect_true(any(grepl("^description: .*regression", frontmatter)))
  for (ref in c("tiers.md", "api.md", "pitfalls.md")) {
    expect_true(file.exists(file.path(dirname(skill), "references",
                                      ref)))
  }
})

test_that("kogumo_install_skills copies and is idempotent", {
  dest <- file.path(tempdir(), "kogumo-skills-test", ".agents",
                    "skills")
  on.exit(unlink(file.path(tempdir(), "kogumo-skills-test"),
                 recursive = TRUE), add = TRUE)
  expect_equal(kogumo_install_skills(dest), dest)
  installed <- file.path(dest, "kogumo-regression", "SKILL.md")
  expect_true(file.exists(installed))
  bundled <- file.path(kogumo_skills_path(), "kogumo-regression",
                       "SKILL.md")
  expect_identical(readBin(installed, "raw", file.info(installed)$size),
                   readBin(bundled, "raw", file.info(bundled)$size))
  expect_equal(kogumo_install_skills(dest), dest)
})

test_that("kogumo_install_skills refuses a differing copy", {
  dest <- file.path(tempdir(), "kogumo-skills-conflict", "skills")
  on.exit(unlink(file.path(tempdir(), "kogumo-skills-conflict"),
                 recursive = TRUE), add = TRUE)
  kogumo_install_skills(dest)
  target <- file.path(dest, "kogumo-regression", "SKILL.md")
  writeLines("locally edited", target)
  expect_error(kogumo_install_skills(dest), "differ")
  expect_equal(readLines(target), "locally edited")
  kogumo_install_skills(dest, overwrite = TRUE)
  bundled <- file.path(kogumo_skills_path(), "kogumo-regression",
                       "SKILL.md")
  expect_identical(readBin(target, "raw", file.info(target)$size),
                   readBin(bundled, "raw", file.info(bundled)$size))
})
