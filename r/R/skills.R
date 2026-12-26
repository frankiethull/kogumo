# SPDX-License-Identifier: Apache-2.0
# Bundled agent skill: usage instructions that ship with the package.
# Canonical source is .agents/skills/kogumo-regression/ in the repo;
# a generated copy ships in inst/skills/. Nothing is written anywhere
# until kogumo_install_skills() is called explicitly.

#' Path to the bundled agent skills
#'
#' The kogumo package ships a usage-facing agent skill (instructions
#' that teach an agent harness how to solve regression problems with
#' kogumo) inside the installed package, version-matched to the API.
#'
#' @return Path to the directory holding one subdirectory per skill,
#'   each containing a `SKILL.md` file.
#' @export
kogumo_skills_path <- function() {
  path <- system.file("skills", package = "kogumo")
  if (!nzchar(path) || !dir.exists(path)) {
    stop("bundled skills not found; the installed package may be ",
         "incomplete")
  }
  path
}

.kogumo_bundled_skills <- function() {
  root <- kogumo_skills_path()
  dirs <- list.dirs(root, full.names = TRUE, recursive = FALSE)
  dirs[file.exists(file.path(dirs, "SKILL.md"))]
}

.kogumo_dir_identical <- function(src, dst) {
  src_files <- list.files(src, recursive = TRUE, all.files = TRUE,
                          no.. = TRUE)
  dst_files <- list.files(dst, recursive = TRUE, all.files = TRUE,
                          no.. = TRUE)
  if (!identical(sort(src_files), sort(dst_files))) {
    return(FALSE)
  }
  all(vapply(src_files, function(rel) {
    identical(readBin(file.path(src, rel), "raw",
                      file.info(file.path(src, rel))$size),
              readBin(file.path(dst, rel), "raw",
                      file.info(file.path(dst, rel))$size))
  }, logical(1)))
}

#' Install the bundled agent skills into a project
#'
#' Copies the bundled skills into a project's skills directory so an
#' agent harness working there can load them. The default destination
#' is `./.agents/skills`, the general community-standard location.
#' Identical existing copies are left alone; a differing existing
#' copy is an error unless `overwrite = TRUE`, in which case it is
#' replaced. Nothing is written until this is called explicitly.
#'
#' @param dest Directory that will contain one subdirectory per
#'   skill. Default `./.agents/skills` under the working directory.
#' @param overwrite Replace existing skill directories whose
#'   contents differ from the bundled copy.
#' @return The destination directory, invisibly.
#' @export
kogumo_install_skills <- function(dest = file.path(".agents", "skills"),
                                  overwrite = FALSE) {
  skills <- .kogumo_bundled_skills()
  if (length(skills) == 0L) {
    stop("no bundled skills found under ", kogumo_skills_path())
  }
  conflicts <- character(0)
  for (skill in skills) {
    target <- file.path(dest, basename(skill))
    if (dir.exists(target) && !.kogumo_dir_identical(skill, target)) {
      conflicts <- c(conflicts, basename(skill))
    }
  }
  if (length(conflicts) > 0L && !overwrite) {
    stop("existing skill(s) differ from the bundled copy: ",
         paste(conflicts, collapse = ", "), " under ", dest,
         "; pass overwrite = TRUE to replace")
  }
  dir.create(dest, recursive = TRUE, showWarnings = FALSE)
  for (skill in skills) {
    target <- file.path(dest, basename(skill))
    if (dir.exists(target) && .kogumo_dir_identical(skill, target)) {
      next
    }
    if (dir.exists(target)) {
      unlink(target, recursive = TRUE)
    }
    dir.create(target, recursive = TRUE, showWarnings = FALSE)
    files <- list.files(skill, recursive = TRUE, all.files = TRUE,
                        no.. = TRUE)
    for (rel in files) {
      dir.create(dirname(file.path(target, rel)), recursive = TRUE,
                 showWarnings = FALSE)
      if (!file.copy(file.path(skill, rel), file.path(target, rel),
                     overwrite = TRUE)) {
        stop("failed to copy ", rel, " to ", target)
      }
    }
  }
  invisible(dest)
}
